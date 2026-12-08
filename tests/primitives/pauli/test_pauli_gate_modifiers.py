"""Check Pauli gates and phased SELECT terms through the public modifiers."""

from typing import no_type_check

import numpy as np
import pytest
import zixy.qubit.operator as zqo
from guppylang import guppy
from guppylang.std.builtins import array
from guppylang.std.quantum import qubit

from guppyalgos.algorithms.select import select_pauli_term
from guppyalgos.primitives.pauli import pauli_to_gate
from guppyalgos.testing import assert_unitary_modifiers


@pytest.mark.parametrize(
    ("paulis", "width"),
    [
        ("X0 Y1 Z2", 3),
        ("X0 X1 X3", 4),
        ("X1 Y2 Z3", 4),
        ("X3", 4),
        ("Y2 Z3", 4),
    ],
)
def test_pauli_gate_modifiers(paulis: str, width: int) -> None:
    """Check Pauli gates with mixed axes and sparse support in all four modes."""
    pauli = zqo.String.from_str(paulis, width)
    expected = pauli.to_sparse_matrix(True).toarray()
    assert_unitary_modifiers(
        pauli_to_gate(pauli, width), width, expected_unitary=expected
    )


def test_phased_lcu_term_modifiers() -> None:
    """Preserve the coefficient phase across both levels of control."""
    pauli = zqo.String.from_str("Y0", 1)
    phase = 0.37
    gate = select_pauli_term(pauli, 1, phase)

    @guppy.comptime(unitary=True)
    @no_type_check
    def circuit(qs: array[qubit, 2]) -> None:
        gate(qs[0], [qs[1]])

    expected = np.eye(4, dtype=complex)
    expected[2:, 2:] = (
        np.exp(1j * np.pi * phase) * pauli.to_sparse_matrix(True).toarray()
    )
    assert_unitary_modifiers(circuit, 2, expected_unitary=expected)
