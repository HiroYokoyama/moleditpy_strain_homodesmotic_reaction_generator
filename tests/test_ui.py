"""
Headless tests for ui.py (PySide6 dialog / worker / menu wiring).

tests/conftest.py installs rich PySide6 stubs before this module is imported,
so ``ui.QDialog is not None`` and the real dialog/worker classes defined in
``ui.py`` are exercised directly (no real Qt runtime, no GUI).
"""

from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from strain_homodesmotic_reaction_generator import ui  # noqa: E402
from strain_homodesmotic_reaction_generator.core import (  # noqa: E402
    AnalysisResult,
    BalanceTerm,
    Chem,
    EnvironmentMatch,
    analyze_molecule,
)
from strain_homodesmotic_reaction_generator.data import UserSpecies  # noqa: E402
from collections import Counter  # noqa: E402
import dataclasses  # noqa: E402
import types  # noqa: E402


pytestmark = pytest.mark.skipif(Chem is None, reason="RDKit is not available")


# ---------------------------------------------------------------------------
# Fake PluginContext
# ---------------------------------------------------------------------------


class _FakeContext:
    def __init__(self, molecule=None, load_from_smiles=False):
        self._molecule = molecule
        self.status_messages = []
        self.windows = {}
        self._loaded_smiles = []
        if load_from_smiles:
            self.load_from_smiles = self._load_from_smiles

    def _load_from_smiles(self, smiles):
        self._loaded_smiles.append(smiles)

    @property
    def current_molecule(self):
        return self._molecule

    def get_main_window(self):
        return None

    def show_status_message(self, message, timeout=3000):
        self.status_messages.append((message, timeout))

    def register_window(self, key, window):
        self.windows[key] = window

    def get_window(self, key):
        return self.windows.get(key)


# ---------------------------------------------------------------------------
# Module-level helpers
# ---------------------------------------------------------------------------


def test_status_calls_show_status_message_when_present():
    ctx = _FakeContext()
    ui._status(ctx, "hello", 1234)
    assert ctx.status_messages == [("hello", 1234)]


def test_status_no_op_when_context_lacks_hook():
    class _Bare:
        pass

    # Must not raise.
    ui._status(_Bare(), "hello")


def test_current_molecule_reads_context_attribute():
    mol = Chem.MolFromSmiles("CC")
    ctx = _FakeContext(molecule=mol)
    assert ui._current_molecule(ctx) is mol


def test_load_smiles_with_host_true_when_supported():
    ctx = _FakeContext(load_from_smiles=True)
    assert ui._load_smiles_with_host(ctx, "CC") is True
    assert ctx._loaded_smiles == ["CC"]


def test_load_smiles_with_host_false_when_unsupported():
    ctx = _FakeContext()
    assert ui._load_smiles_with_host(ctx, "CC") is False


# ---------------------------------------------------------------------------
# Dialog: no molecule loaded
# ---------------------------------------------------------------------------


def test_dialog_refresh_analysis_no_molecule_loaded():
    ctx = _FakeContext(molecule=None)
    dialog = ui.HomodesmoticAnalyzerDialog(ctx)

    assert dialog.table.rowCount() == 0
    assert "No molecule is loaded" in dialog.equation_box.toHtml()
    assert dialog.warning_label.isVisible() is False
    assert ("No molecule is loaded.", 3000) in ctx.status_messages


def test_dialog_refresh_analysis_empty_molecule():
    mol = Chem.MolFromSmiles("")
    ctx = _FakeContext(molecule=mol)
    dialog = ui.HomodesmoticAnalyzerDialog(ctx)

    assert dialog.table.rowCount() == 0
    assert dialog.last_result.target_smiles == ""


def test_dialog_refresh_analysis_no_rdkit(monkeypatch):
    monkeypatch.setattr(ui, "Chem", None)
    ctx = _FakeContext(molecule=Chem.MolFromSmiles("CC"))
    dialog = ui.HomodesmoticAnalyzerDialog(ctx)

    assert ("RDKit is not available.", 5000) in ctx.status_messages


# ---------------------------------------------------------------------------
# Dialog: worker success / error flow (QThread stub runs synchronously)
# ---------------------------------------------------------------------------


def test_dialog_refresh_analysis_success_populates_table():
    mol = Chem.MolFromSmiles("CC")
    ctx = _FakeContext(molecule=mol)
    dialog = ui.HomodesmoticAnalyzerDialog(ctx)

    assert dialog.table.rowCount() >= 1
    assert dialog.analyze_button.isEnabled() is True
    assert "CC" in dialog.equation_box.toHtml() or dialog.equation_box.toHtml() != ""
    assert any("Detected" in m for m, _t in ctx.status_messages)


def test_dialog_refresh_analysis_error_shows_message_box(monkeypatch):
    ui._QMessageBox_calls = []

    def _boom(mol, *args, **kwargs):
        raise RuntimeError("kaboom")

    monkeypatch.setattr(ui, "analyze_molecule", _boom)
    ctx = _FakeContext(molecule=Chem.MolFromSmiles("CC"))

    import PySide6.QtWidgets as qtw

    qtw.QMessageBox.critical_calls.clear()
    dialog = ui.HomodesmoticAnalyzerDialog(ctx)

    assert dialog.analyze_button.isEnabled() is True
    assert len(qtw.QMessageBox.critical_calls) == 1
    _parent, title, text = qtw.QMessageBox.critical_calls[0]
    assert title == "Analysis Failed"
    assert "kaboom" in text
    assert ("Analysis failed.", 5000) in ctx.status_messages


def test_on_analysis_success_elemental_balance_no_scipy(monkeypatch):
    ctx = _FakeContext(molecule=None)
    dialog = ui.HomodesmoticAnalyzerDialog(ctx)

    result = AnalysisResult(
        "CC",
        Counter({"C": 2}),
        Counter({"C": 2}),
        Counter(),
        (),
        (),
        Counter(),
        Counter(),
        (EnvironmentMatch("primary-primary", 1, "CC", "desc", (0, 1)),),
        "CC -> CC",
        "<p>CC -&gt; CC</p>",
        True,
        Counter(),
        Counter(),
        "Unbalanced",
        Counter(),
        Counter(),
    )
    dialog.on_analysis_success(result)

    assert dialog.warning_label.isVisible() is True
    assert "No exact MILP solution" in dialog.warning_label.text()


def test_on_analysis_success_elemental_balance_with_scipy(monkeypatch):
    ctx = _FakeContext(molecule=None)
    dialog = ui.HomodesmoticAnalyzerDialog(ctx)

    result = dataclasses.replace(dialog.last_result, is_elemental_balance=True)
    dialog.on_analysis_success(result)

    assert dialog.warning_label.isVisible() is True
    assert "No exact MILP solution" in dialog.warning_label.text()


# ---------------------------------------------------------------------------
# Table population: left/right balance terms and colored rows
# ---------------------------------------------------------------------------


def test_populate_table_includes_left_and_right_balance_terms():
    ctx = _FakeContext(molecule=None)
    dialog = ui.HomodesmoticAnalyzerDialog(ctx)

    result = AnalysisResult(
        "CC",
        Counter(),
        Counter(),
        Counter(),
        (BalanceTerm("left term", "C", 2, ""),),
        (BalanceTerm("right term", "N", 1, "custom desc"),),
        Counter(),
        Counter(),
        (EnvironmentMatch("match", 3, "CC", "desc", (0, 1)),),
        "text",
        "<p>html</p>",
        False,
        Counter(),
        Counter(),
        "Unbalanced",
        Counter(),
        Counter(),
    )

    dialog._populate_table(result)

    assert dialog.table.rowCount() == 3
    roles = [dialog.table.item(row, ui._COL_ROLE).text() for row in range(3)]
    names = [dialog.table.item(row, ui._COL_NAME).text() for row in range(3)]
    assert roles == ["Reference", "Left balance", "Right balance"]
    assert names == ["match", "left term", "right term"]
    # Load Species buttons were attached to every row.
    for row in range(3):
        assert dialog.table.cellWidget(row, ui._COL_ACTION) is not None


def test_populate_table_skips_zero_count_terms():
    ctx = _FakeContext(molecule=None)
    dialog = ui.HomodesmoticAnalyzerDialog(ctx)

    result = AnalysisResult(
        "CC",
        Counter(),
        Counter(),
        Counter(),
        (BalanceTerm("zero-left", "C", 0, ""),),
        (BalanceTerm("zero-right", "N", 0, ""),),
        Counter(),
        Counter(),
        (EnvironmentMatch("zero-match", 0, "CC", "desc", (0, 1)),),
        "text",
        "<p>html</p>",
        False,
        Counter(),
        Counter(),
        "Unbalanced",
        Counter(),
        Counter(),
    )

    dialog._populate_table(result)

    assert dialog.table.rowCount() == 0


# ---------------------------------------------------------------------------
# load_reference
# ---------------------------------------------------------------------------


def test_load_reference_uses_host_importer_when_available():
    ctx = _FakeContext(molecule=None, load_from_smiles=True)
    dialog = ui.HomodesmoticAnalyzerDialog(ctx)

    dialog.load_reference("CCO")

    assert ctx._loaded_smiles == ["CCO"]
    assert any(
        "Loaded reference from SMILES: CCO" in m for m, _t in ctx.status_messages
    )


def test_load_reference_shows_information_box_when_unsupported():
    import PySide6.QtWidgets as qtw

    qtw.QMessageBox.information_calls.clear()
    ctx = _FakeContext(molecule=None)
    dialog = ui.HomodesmoticAnalyzerDialog(ctx)

    dialog.load_reference("CCO")

    assert len(qtw.QMessageBox.information_calls) == 1
    assert any(
        "SMILES importer is not available." in m for m, _t in ctx.status_messages
    )


class _HostContext(_FakeContext):
    """A context with a host document that can be cleared."""

    def __init__(self, smiles, unsaved_ok=True):
        super().__init__(Chem.MolFromSmiles(smiles), load_from_smiles=True)
        data = types.SimpleNamespace(atoms={0: "C"})
        self.host = types.SimpleNamespace(
            state_manager=types.SimpleNamespace(data=data),
            init_manager=types.SimpleNamespace(current_file_path="first.pmeprj"),
            edit_actions_manager=types.SimpleNamespace(clear_all=self._clear_all),
        )
        self.unsaved_ok = unsaved_ok

    def get_main_window(self):
        return self.host

    def _clear_all(self):
        if not self.unsaved_ok:
            return False
        self.host.state_manager.data.atoms = {}
        self.host.init_manager.current_file_path = None
        self._molecule = None
        ui.reset_session_state()
        return True


@pytest.fixture
def ask():
    """Set the answer of the next question box; returns the asked texts."""
    import PySide6.QtWidgets as qtw

    box = qtw.QMessageBox
    box.question_calls.clear()

    def answer(name):
        box.question_answer = name
        return box.question_calls

    yield answer
    box.question_answer = "Yes"
    ui.reset_session_state()


def test_load_reference_replaces_the_open_molecule_and_keeps_the_entries(ask):
    asked = ask("Yes")
    ctx = _HostContext("C1CC1")
    dialog = ui.HomodesmoticAnalyzerDialog(ctx)
    dialog.apply_new_entry(("species", UserSpecies("CCCCCC", "hexane")))
    dialog.load_reference("CCO")
    assert len(asked) == 1
    assert not ctx.host.state_manager.data.atoms
    assert ctx._loaded_smiles == ["CCO"]
    assert [s.smiles for s in dialog.user_species] == ["CCCCCC"]
    assert [s.smiles for s in ui._session["user_species"]] == ["CCCCCC"]


@pytest.mark.parametrize(
    "answer, unsaved_ok, loaded",
    [("No", True, ["CCO"]), ("Cancel", True, []), ("Yes", False, [])],
)
def test_load_reference_can_add_or_be_cancelled(ask, answer, unsaved_ok, loaded):
    ask(answer)
    ctx = _HostContext("C1CC1", unsaved_ok)
    dialog = ui.HomodesmoticAnalyzerDialog(ctx)
    dialog.load_reference("CCO")
    assert ctx._loaded_smiles == loaded
    assert ctx.host.state_manager.data.atoms


def test_changing_only_the_side_of_a_species_is_pending():
    ctx = _FakeContext(molecule=Chem.MolFromSmiles("C1CC1"))
    dialog = ui.HomodesmoticAnalyzerDialog(ctx)
    left = UserSpecies("CCC", "", True, "left")
    dialog.last_result = dataclasses.replace(dialog.last_result, user_species=(left,))
    dialog.user_species = [left]
    assert dialog._pending_changes() == 0
    dialog.user_species = [UserSpecies("CCC", "", True, "right")]
    assert dialog._pending_changes() == 1


# ---------------------------------------------------------------------------
# export_analysis
# ---------------------------------------------------------------------------


def test_an_old_analysis_is_exported_only_after_a_question(ask, tmp_path):
    import PySide6.QtWidgets as qtw

    out_file = tmp_path / "draft.txt"
    qtw.QFileDialog._next_return = (str(out_file), "Text Files (*.txt)")
    ctx = _HostContext("C1CC1")
    dialog = ui.HomodesmoticAnalyzerDialog(ctx)
    dialog.last_result = analyze_molecule(ctx.current_molecule)

    asked = ask("No")
    ctx.host.init_manager.current_file_path = "renamed.pmeprj"
    dialog.export_analysis()
    assert not asked
    assert "File: renamed.pmeprj" in out_file.read_text(encoding="utf-8")
    out_file.unlink()

    ctx._molecule = Chem.MolFromSmiles("CCO")
    ctx.host.init_manager.current_file_path = "second.pmeprj"
    dialog.export_analysis()
    assert len(asked) == 1 and not out_file.exists()
    dialog.test_equation()
    assert len(asked) == 2

    ask("Yes")
    dialog.export_analysis()
    assert "File: first.pmeprj" in out_file.read_text(encoding="utf-8")


def test_export_analysis_returns_early_when_no_path_chosen():
    import PySide6.QtWidgets as qtw

    qtw.QFileDialog._next_return = ("", "")
    ctx = _FakeContext(molecule=None)
    dialog = ui.HomodesmoticAnalyzerDialog(ctx)

    before = len(ctx.status_messages)
    dialog.export_analysis()

    assert len(ctx.status_messages) == before


def test_export_analysis_success_writes_file(tmp_path):
    import PySide6.QtWidgets as qtw

    out_file = tmp_path / "draft.html"
    qtw.QFileDialog._next_return = (str(out_file), "HTML Files (*.html)")
    ctx = _FakeContext(molecule=None)
    dialog = ui.HomodesmoticAnalyzerDialog(ctx)

    dialog.export_analysis()

    assert out_file.exists()
    assert any(f"Analysis exported to {out_file}" in m for m, _t in ctx.status_messages)


def test_export_analysis_failure_shows_message_box(tmp_path, monkeypatch):
    import PySide6.QtWidgets as qtw

    out_file = tmp_path / "draft.html"
    qtw.QFileDialog._next_return = (str(out_file), "HTML Files (*.html)")
    qtw.QMessageBox.critical_calls.clear()

    def _boom(path, result, current_file_path=None):
        raise OSError("disk full")

    monkeypatch.setattr(ui, "export_analysis", _boom)
    ctx = _FakeContext(molecule=None)
    dialog = ui.HomodesmoticAnalyzerDialog(ctx)

    dialog.export_analysis()

    assert len(qtw.QMessageBox.critical_calls) == 1
    assert any("Export failed: disk full" in m for m, _t in ctx.status_messages)


def test_export_analysis_uses_current_file_path_from_main_window(tmp_path):
    import PySide6.QtWidgets as qtw

    out_file = tmp_path / "draft.html"
    qtw.QFileDialog._next_return = (str(out_file), "HTML Files (*.html)")

    class _InitManager:
        current_file_path = "molecule.pmeprj"

    class _MainWindow:
        init_manager = _InitManager()

    class _CtxWithMainWindow(_FakeContext):
        def get_main_window(self):
            return _MainWindow()

    ctx = _CtxWithMainWindow(molecule=None)
    dialog = ui.HomodesmoticAnalyzerDialog(ctx)

    dialog.export_analysis()

    text = out_file.read_text(encoding="utf-8")
    assert "molecule.pmeprj" in text


# ---------------------------------------------------------------------------
# open_analyzer_dialog
# ---------------------------------------------------------------------------


def test_open_analyzer_dialog_reports_missing_pyside6(monkeypatch):
    monkeypatch.setattr(ui, "QDialog", None)
    ctx = _FakeContext()

    ui.open_analyzer_dialog(ctx)

    assert ("PySide6 is not available.", 5000) in ctx.status_messages


def test_open_analyzer_dialog_reports_missing_rdkit(monkeypatch):
    monkeypatch.setattr(ui, "Chem", None)
    ctx = _FakeContext()

    ui.open_analyzer_dialog(ctx)

    assert ("RDKit is not available.", 5000) in ctx.status_messages


def test_open_analyzer_dialog_reuses_existing_window():
    calls = []

    class _ExistingWindow:
        def show(self):
            calls.append("show")

        def raise_(self):
            calls.append("raise_")

        def activateWindow(self):
            calls.append("activateWindow")

        def refresh_analysis(self):
            calls.append("refresh_analysis")

    ctx = _FakeContext()
    ctx.windows[ui.WINDOW_ID] = _ExistingWindow()

    ui.open_analyzer_dialog(ctx)

    assert calls == ["show", "raise_", "activateWindow", "refresh_analysis"]


def test_open_analyzer_dialog_creates_and_registers_new_window():
    ctx = _FakeContext(molecule=None)

    ui.open_analyzer_dialog(ctx)

    assert ui.WINDOW_ID in ctx.windows
    assert isinstance(ctx.windows[ui.WINDOW_ID], ui.HomodesmoticAnalyzerDialog)
