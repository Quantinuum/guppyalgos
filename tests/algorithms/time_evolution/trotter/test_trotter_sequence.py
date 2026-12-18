"""Modifier coverage for a scheduled Trotter sequence."""

from typing import no_type_check

import numpy as np
import pytest
import zixy.qubit.operator as zqo
from guppylang import guppy
from guppylang.std.builtins import array
from guppylang.std.quantum import qubit
from scipy.linalg import expm

from guppyalgos.algorithms.time_evolution.trotter import trotter_from_sequence
from guppyalgos.testing import assert_unitary_modifiers


def test_trotter_sequence_without_terms() -> None:
    """A nonempty sequence must reference an existing term."""
    with pytest.raises(IndexError, match="term index out of range"):
        trotter_from_sequence([], [(0, 1.0)], 1)


@pytest.mark.parametrize(
    ("paulis", "sequence"),
    [
        pytest.param("(0.5, Z0)", [], id="empty"),
        pytest.param("(0.3, I0)", [(0, -1.0)], id="identity-phase"),
        pytest.param(
            "(0.5, Z0), (0.2, X0), (0.3, I0)",
            [(0, 0.25), (1, -0.5), (0, 0.75), (2, 1.0)],
            id="signed-repeated-terms",
        ),
        pytest.param(
            "(0.4, X0 X1), (-0.2, X0 Y1)",
            [(1, 1.0), (0, 0.5)],
            id="reordered-two-qubit-terms",
        ),
    ],
)
def test_trotter_sequence_modifiers(
    paulis: str, sequence: list[tuple[int, float]]
) -> None:
    """Check all modifiers against the ordered product of Pauli exponentials."""
    ham_op = zqo.RealTermSum.from_str(paulis)
    n_qubits = len(ham_op.qubits)
    terms: list[zqo.RealTerm] = list(ham_op)
    time_step = 0.43
    step = trotter_from_sequence(terms, sequence, n_qubits)

    @guppy(unitary=True)
    @no_type_check
    def circuit(qs: array[qubit, n_qubits]) -> None:
        step(qs, time_step)

    expected = np.eye(2**n_qubits, dtype=complex)
    for index, factor in sequence:
        matrix = terms[index].to_sparse_matrix(True).toarray()
        expected = expm(-0.5j * np.pi * time_step * factor * matrix) @ expected

    assert_unitary_modifiers(circuit, n_qubits, expected_unitary=expected)
