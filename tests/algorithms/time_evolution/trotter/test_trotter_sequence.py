"""Modifier coverage for a scheduled Trotter sequence."""

from typing import no_type_check

import numpy as np
import zixy.qubit.pauli as zqp
from guppylang import guppy
from guppylang.std.builtins import array
from guppylang.std.quantum import qubit
from scipy.linalg import expm

from guppyalgos.algorithms.time_evolution.trotter import trotter_from_sequence
from guppyalgos.testing import assert_unitary_modifiers


def test_trotter_sequence_modifiers() -> None:
    """Check the adjoint order and the controlled phase of a signed schedule."""
    ham_op = zqp.RealTermSum.from_str("(0.5, Z0), (0.2, X0), (0.3, I0)")
    terms: list[zqp.RealTerm] = list(ham_op.to_terms())  # ty: ignore[invalid-assignment]
    sequence = [(0, 0.25), (1, -0.5), (0, 0.75), (2, 1.0)]
    time_step = 0.43
    step = trotter_from_sequence(terms, sequence, 1)

    @guppy(unitary=True)
    @no_type_check
    def circuit(qs: array[qubit, 1]) -> None:
        step(qs, time_step)

    expected = np.eye(2, dtype=complex)
    for index, factor in sequence:
        matrix = terms[index].to_sparse_matrix(True).toarray()
        expected = expm(-0.5j * np.pi * time_step * factor * matrix) @ expected

    assert_unitary_modifiers(circuit, 1, expected_unitary=expected)
