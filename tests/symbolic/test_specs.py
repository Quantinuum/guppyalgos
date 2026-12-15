"""Tests for the symbolic reference specifications."""

from dd.autoref import BDD

from guppyalgos.testing.symbolic.specs import if_else
from guppyalgos.testing.symbolic.symint import SymBit, SymInt


def test_if_else_nested_lists():
    """Select [C, D, A, B] when c holds and [A, B, C, D] otherwise.

    Each letter is a two-bit SymInt register, with values 0, 1, 2 and 3
    respectively. Selection preserves the list of registers.
    """
    bdd = BDD()
    bdd.declare("c")
    c = SymBit(bdd.var("c"))
    # SymInt stores the least significant bit first.
    A = SymInt([SymBit(bdd.false), SymBit(bdd.false)])  # 0
    B = SymInt([SymBit(bdd.true), SymBit(bdd.false)])  # 1
    C = SymInt([SymBit(bdd.false), SymBit(bdd.true)])  # 2
    D = SymInt([SymBit(bdd.true), SymBit(bdd.true)])  # 3

    selected = if_else(c, [C, D, A, B], [A, B, C, D])
    cases = [(False, [0, 1, 2, 3]), (True, [2, 3, 0, 1])]
    for control_value, expected_values in cases:
        for register, expected in zip(selected, expected_values, strict=True):
            assert isinstance(register, SymInt)
            assert bdd.let({"c": control_value}, (register == expected).f) == bdd.true
