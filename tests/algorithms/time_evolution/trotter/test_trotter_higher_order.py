"""Tests for recursive higher-order Suzuki--Trotter formulas."""

from __future__ import annotations

from typing import no_type_check

import numpy as np
import pytest
import zixy.qubit.pauli as zqp
from guppylang import guppy
from guppylang.std.builtins import array
from guppylang.std.quantum import qubit
from scipy.linalg import expm

from guppyalgos.algorithms.time_evolution.trotter import (
    suzuki_sequence,
    trotter_from_sequence,
    trotter_higher_order,
)
from guppyalgos.testing import (
    assert_unitary_modifiers,
    get_unitary,
)


def _sequence_matrix(
    ham_op: zqp.RealTermSum,
    time_step: float,
    order: int,
) -> np.ndarray:
    terms: list[zqp.RealTerm] = list(  # ty: ignore[invalid-assignment]
        ham_op.to_terms()
    )
    unitary = np.eye(2 ** len(ham_op.qubits), dtype=np.complex128)

    for term_index, time_factor in suzuki_sequence(len(terms), order):
        term_matrix = terms[term_index].to_sparse_matrix(True).toarray()
        unitary = expm(-0.5j * np.pi * time_step * time_factor * term_matrix) @ unitary

    return unitary


def _higher_order_unitary(
    ham_op: zqp.RealTermSum, order: int, time_step: float
) -> np.ndarray:
    """Return a one-qubit higher-order Trotter unitary for a fixed time step."""
    trotter_step = trotter_higher_order(ham_op, 1, order)

    @guppy
    @no_type_check
    def main(state_qreg: array[qubit, 1]) -> None:
        trotter_step(state_qreg, time_step)

    return get_unitary(main, 1)


@pytest.mark.parametrize(
    ("order", "paulis"),
    [
        (2, "(0.5, Z0), (0.1, X0)"),
        (4, "(0.5, Z0), (0.1, X0)"),
        (4, "(0.5, I0)"),
    ],
)
def test_higher_order_trotter_modifiers(order: int, paulis: str) -> None:
    """Check generated circuits against the corresponding matrix recursion."""
    ham_op = zqp.RealTermSum.from_str(paulis)
    time_step = 0.3
    trotter_step = trotter_higher_order(ham_op, 1, order)

    @guppy(unitary=True)
    @no_type_check
    def circuit(qs: array[qubit, 1]) -> None:
        trotter_step(qs, time_step)

    assert_unitary_modifiers(
        circuit, 1, expected_unitary=_sequence_matrix(ham_op, time_step, order)
    )


@pytest.mark.parametrize(
    ("order", "expected_local_order"),
    [(2, 3), (4, 5), (6, 7)],
)
def test_higher_order_trotter_converges_to_exact_unitary(
    order: int, expected_local_order: int
) -> None:
    """Check local error scaling against the exact matrix exponential."""
    ham_op = zqp.RealTermSum.from_str("(0.5, Z0), (0.1, X0)")
    hamiltonian_matrix = ham_op.to_sparse_matrix(True).toarray()
    time_steps = [0.2, 0.1]
    errors = []

    for time_step in time_steps:
        actual = _higher_order_unitary(ham_op, order, time_step)
        exact = expm(-0.5j * np.pi * time_step * hamiltonian_matrix)

        phase = np.vdot(exact, actual)
        phase /= abs(phase)
        errors.append(np.linalg.norm(actual - phase * exact, ord="fro"))

    observed_ratio = errors[0] / errors[1]
    assert observed_ratio > 2**expected_local_order / 4


def test_fourth_order_recursion_uses_suzuki_coefficient() -> None:
    """Check the five recursively scaled second-order stages."""
    second_order = suzuki_sequence(2, 2)
    fourth_order = suzuki_sequence(2, 4)
    p_2 = 1.0 / (4.0 - 4.0 ** (1.0 / 3.0))
    expected_scales = [p_2, p_2, 1.0 - 4.0 * p_2, p_2, p_2]

    stage_length = len(second_order)
    assert len(fourth_order) == 5 * stage_length
    for stage, scale in enumerate(expected_scales):
        expected = [
            (term_index, scale * time_factor)
            for term_index, time_factor in second_order
        ]
        start = stage * stage_length
        assert fourth_order[start : start + stage_length] == expected


@pytest.mark.parametrize("order", [0, 1, 3, 5, 2.0, True])
def test_higher_order_trotter_rejects_invalid_order(order: object) -> None:
    """Only even integer orders greater than or equal to two are supported."""
    ham_op = zqp.RealTermSum.from_str("(0.5, Z0)")

    with pytest.raises(ValueError, match="even integer"):
        trotter_higher_order(ham_op, 1, order)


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
