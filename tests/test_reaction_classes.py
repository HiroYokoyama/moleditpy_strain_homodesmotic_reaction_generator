"""Reaction classes as defined by Wheeler, Houk, Schleyer and Allen (JACS 2009, 131, 2547).

Homodesmotic asks for equal numbers of each C-C bond type by hybridization, beside
equal carbon groups. Equal groups alone are the hypohomodesmotic class.
"""

import pytest

pytest.importorskip("rdkit")

from strain_homodesmotic_reaction_generator import core  # noqa: E402
from strain_homodesmotic_reaction_generator.core import (  # noqa: E402
    Chem,
    analyze_molecule,
    build_equation_check_html,
    build_equation_check_text,
    check_equation,
    get_reaction_type_color,
)


@pytest.mark.parametrize(
    "equation",
    [
        # One Csp2-Csp2 and one Csp3-Csp3 bond become two Csp3-Csp2 bonds.
        "C=CC=C + CC -> 2 CC=C",
        # Cyclooctatetraene: four Csp2-Csp2 single bonds are lost.
        "C1=CC=CC=CC=C1 + 4 CC -> 4 CC=CC",
        "C1=CCCC=C1 + 3 CC -> CCCC + 2 CC=CC",
        "C=Cc1ccccc1 + CC -> CC=C + Cc1ccccc1",
        "C#Cc1ccccc1 + CC -> CC#C + Cc1ccccc1",
        # Heteroatoms do not change what is asked of the C-C bonds.
        "COC(=O)C(=O)OC + CCC -> COC(C)=O + CCC(=O)OC",
        # Equal hybridization and equal hydrogen counts, but not equal groups:
        # still hypohomodesmotic for a hydrocarbon.
        "C=C + 2 CC(C)C -> CC=CC + 2 CCC",
    ],
)
def test_lost_carbon_bond_types_are_only_hypohomodesmotic(equation):
    check = check_equation(equation)
    assert check.reaction_type == "Hypohomodesmotic"
    assert core.HYPOHOMODESMOTIC_NOTE in build_equation_check_text(check)
    assert "not a homodesmotic reaction" in build_equation_check_html(check)


@pytest.mark.parametrize(
    "equation",
    [
        # All bonds are Csp3-Csp3, so nothing changes for alkanes.
        "C1CC1 + 3 CC -> 3 CCC",
        "C1CCCC1 + 5 CC -> 5 CCC",
        "C1=CCC1 + 2 CC -> CCCC + CC=CC",
        "C=C1CC1 + 2 CC -> CCCC + CC(=C)C",
        "CCC#N + CC -> CCC + CC#N",
    ],
)
def test_conserved_carbon_bond_types_are_homodesmotic(equation):
    check = check_equation(equation)
    assert check.reaction_type == "Homodesmotic"
    assert core.HYPOHOMODESMOTIC_NOTE not in build_equation_check_text(check)


def test_a_diene_on_the_other_side_keeps_the_conjugation():
    check = check_equation("C1=CC=CC=CC=C1 + 8 CC=C -> 4 CC=CC + 4 C=CC=C")
    assert check.reaction_type == "Hyperhomodesmotic"


def test_the_weaker_and_stronger_classes_are_unchanged():
    assert check_equation("CC=C + CC -> CCC + C=C").reaction_type == "Isodesmic"
    assert check_equation("C1CC1 + 3 CCC -> 3 CCCC").reaction_type == (
        "Hyperhomodesmotic"
    )


def test_a_non_hydrocarbon_needs_equal_groups():
    """The carbon counts alone are a definition for hydrocarbons."""
    check = check_equation("CCO + CC(C)C -> CC(C)O + CCC")
    assert check.reaction_type == "Isodesmic"


@pytest.mark.skipif(core.milp is None, reason="SciPy is required for the MILP path")
def test_the_generated_draft_for_cyclooctatetraene_says_what_it_is():
    result = analyze_molecule(Chem.MolFromSmiles("C1=CC=CC=CC=C1"))
    assert result.is_elemental_balance is False
    assert result.reaction_type == "Hypohomodesmotic"
    assert core.HYPOHOMODESMOTIC_NOTE in result.equation_text
    assert "not a homodesmotic reaction" in result.equation_html


def test_the_class_has_its_own_color():
    color = get_reaction_type_color("Hypohomodesmotic")
    others = ("Hyperhomodesmotic", "Homodesmotic", "Isodesmic", "Unbalanced")
    assert color not in {get_reaction_type_color(name) for name in others}
