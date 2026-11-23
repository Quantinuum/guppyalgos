"""Tests for first-order Trotterization implementation."""

from typing import no_type_check

import numpy as np
import pytest
import zixy.qubit.operator as zqo
from guppylang import guppy
from guppylang.std.angles import angle
from guppylang.std.builtins import array
from guppylang.std.quantum import qubit, rz
from pytest_lazy_fixtures import lf as lazy_fixture
from scipy.linalg import expm

from guppyalgos.algorithms.time_evolution.trotter import trotter_first_order
from guppyalgos.testing import assert_unitary_modifiers, get_unitary
from guppyalgos.utils import trotter_step_matrix


@pytest.mark.parametrize(
    "ham_op",
    [
        lazy_fixture("op_hermitian_fixture"),
    ],
)
@pytest.mark.parametrize("provide_n_state_qubits", [True, False])
def test_trotter_step_first_order(
    ham_op: zqo.RealTermSum, provide_n_state_qubits: bool
) -> None:
    """Check all modifier modes with explicit and inferred register sizes."""
    n_state_qubits = len(ham_op.qubits)
    width = n_state_qubits if provide_n_state_qubits else None
    trotter_step = trotter_first_order(ham_op, width)
    time_step = 0.3

    @guppy(unitary=True)
    @no_type_check
    def circuit(state_qreg: array[qubit, n_state_qubits]) -> None:
        trotter_step(state_qreg, time_step)

    assert_unitary_modifiers(
        circuit, n_state_qubits, expected_unitary=trotter_step_matrix(ham_op, time_step)
    )


@pytest.mark.parametrize("paulis", ["(0.5, I0)", "(0.5, Z0)", "(0.25, I0), (0.5, Z0)"])
def test_first_order_trotter_identity_phase(paulis: str) -> None:
    """Check the relative phase of identity and Z terms under control and dagger."""
    hamiltonian = zqo.RealTermSum.from_str(paulis)
    time_step = 0.7
    trotter_step = trotter_first_order(hamiltonian, 1)

    @guppy(unitary=True)
    @no_type_check
    def circuit(qs: array[qubit, 1]) -> None:
        trotter_step(qs, time_step)

    assert_unitary_modifiers(
        circuit, 1, expected_unitary=trotter_step_matrix(hamiltonian, time_step)
    )


def test_first_order_trotter_custom_rz_modifiers() -> None:
    """Check that modifiers reach the custom RZ used by the Pauli terms."""
    hamiltonian = zqo.RealTermSum.from_str("(0.5, Z0)")
    time_step = 0.7

    @guppy(unitary=True)
    @no_type_check
    def inverse_rz(target: qubit, theta: angle) -> None:
        rz(target, -theta)

    trotter_step = trotter_first_order(hamiltonian, 1, rz_method=inverse_rz)

    @guppy(unitary=True)
    @no_type_check
    def circuit(qs: array[qubit, 1]) -> None:
        trotter_step(qs, time_step)

    assert_unitary_modifiers(
        circuit, 1, expected_unitary=trotter_step_matrix(hamiltonian, -time_step)
    )


@pytest.mark.parametrize(
    "example",
    [
        lazy_fixture("ham_commuting_comp_basis_fixture"),
        lazy_fixture("ham_noncommuting_fixture"),
    ],
)
def test_first_order_trotter_example_modifiers(
    example: tuple[zqo.RealTermSum, float],
) -> None:
    """Check the commuting and noncommuting examples at their given timesteps."""
    hamiltonian, time_step = example
    width = len(hamiltonian.qubits)
    trotter_step = trotter_first_order(hamiltonian, width)

    @guppy(unitary=True)
    @no_type_check
    def circuit(qs: array[qubit, width]) -> None:
        trotter_step(qs, time_step)

    assert_unitary_modifiers(
        circuit, width, expected_unitary=trotter_step_matrix(hamiltonian, time_step)
    )


def test_first_order_trotter_converges_to_exact_unitary() -> None:
    """Halving the step size should reduce the local error by a factor of four."""
    hamiltonian = zqo.RealTermSum.from_str("(0.5, Z0), (0.1, X0)")
    matrix = hamiltonian.to_sparse_matrix(True).toarray()
    step = trotter_first_order(hamiltonian, 1)

    def local_error(time_step: float) -> float:
        @guppy
        @no_type_check
        def circuit(qs: array[qubit, 1]) -> None:
            step(qs, time_step)

        exact = expm(-0.5j * np.pi * time_step * matrix)
        actual = get_unitary(circuit, 1)
        phase = np.vdot(exact, actual)
        return float(np.linalg.norm(actual - (phase / abs(phase)) * exact))

    assert local_error(0.2) / local_error(0.1) == pytest.approx(4, rel=0.01)
