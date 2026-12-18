"""Pauli Exponential tests."""

from __future__ import annotations

from math import atan, pi
from typing import no_type_check

import numpy as np
import pytest
import zixy.qubit.operator as zqo
from guppylang import guppy
from guppylang.std.angles import angle
from guppylang.std.builtins import array, comptime, control
from guppylang.std.debug import state_result
from guppylang.std.quantum import discard_array, h, qubit
from scipy.linalg import expm
from selene_sim import QuantumReplay, Quest

from guppyalgos.primitives.pauli.pauli_exp import pauli_exp
from guppyalgos.primitives.rotations import (
    comparator_based_rz_cascade,
    n_comparator_based_rz_cascade_ancillas,
)
from guppyalgos.primitives.subroutines.ladders import CXLadderLog, Ladder
from guppyalgos.primitives.utilities.gates import transversal
from guppyalgos.testing import assert_allclose_ignorephase, assert_unitary_modifiers
from guppyalgos.utils import qarray
from tests.primitives.pauli.pauli_exp.pauli_exp_helpers import pauli_exp_matrix


def test_pauli_exp_comparator_rz_modifiers() -> None:
    """Check all four Pauli exponential modifiers with comparator RZ."""
    epsilon = 0.25
    # The half-angle uses one S and an exactly representable tangent of 1/2.
    theta = 1 + 4 * atan(0.5) / pi
    paulis = zqo.String.from_str("Y0 X1", 2)
    gadget = pauli_exp(paulis, 2, rz_method=comparator_based_rz_cascade(epsilon))
    n_ancillas = n_comparator_based_rz_cascade_ancillas(epsilon)

    @guppy(unitary=True)
    @no_type_check
    def circuit(qs: array[qubit, 2]) -> None:
        gadget(qs, angle(theta))

    expected_unitary = pauli_exp_matrix(paulis, 2, theta)
    # Fix the simulator seed so matrix columns see the same retry history.
    assert_unitary_modifiers(
        circuit,
        2,
        expected_unitary=expected_unitary,
        n_extra_qubits=n_ancillas,
        simulator=Quest(random_seed=17),
        threshold=epsilon / 2,
    )


def test_pauli_exp_comparator_rz_control_superposition() -> None:
    """Check that RUS retries preserve coherence between the two control branches."""
    epsilon = 0.25
    theta = 1 + 4 * atan(0.5) / pi
    paulis = zqo.String.from_str("Y0 X1", 2)
    rotate = comparator_based_rz_cascade(epsilon, max_attempts=2)
    gadget = pauli_exp(paulis, 2, rz_method=rotate)
    n_ancillas = n_comparator_based_rz_cascade_ancillas(epsilon)

    @guppy
    @no_type_check
    def superposition() -> None:
        flag = qubit()
        qs = qarray(2)
        h(flag)
        with control(flag):
            gadget(qs, angle(theta))
        result = array(flag, qs.take(0), qs.take(1))
        qs.discard_all_taken()
        state_result("result_state", result)
        discard_array(result)

    expected_unitary = pauli_exp_matrix(paulis, 2, theta)
    zero = np.array([1, 0, 0, 0], dtype=complex)
    expected = np.concatenate([zero, expected_unitary @ zero]) / np.sqrt(2)

    # Each half-rotation measures the ancillas and uncomputes one temporary AND.
    success = [False] * (n_ancillas + 1)
    failure = [*success[:-1], True]
    retry = failure + success
    cases = {
        (1, 1): success + success,
        (2, 1): retry + success,
        (1, 2): success + retry,
        (2, 2): retry + retry,
    }
    replay = QuantumReplay(
        simulator=Quest(),
        measurements=list(cases.values()),
        resume_with_measurement=False,
    )
    emulator = superposition.emulator(3 + n_ancillas).with_simulator(replay)
    shots = emulator.with_shots(len(cases)).run()
    for shot, expected_attempts in zip(shots.results, cases, strict=True):
        attempts = tuple(value for name, value in shot.entries if name == "attempts")
        assert attempts == expected_attempts
        states = Quest.extract_states_dict(shot.entries)
        state = states["result_state"].get_single_state()
        assert_allclose_ignorephase(state, expected)


def test_noncommuting_pauli_exp_with_retry() -> None:
    """Retry the second of two noncommuting rotations without losing the first."""
    theta = 2 * atan(0.25) / pi
    rotate = comparator_based_rz_cascade(0.25, max_attempts=2)
    xx = zqo.String.from_str("X0 X1", 2)
    zx = zqo.String.from_str("Z0 X1", 2)
    first = pauli_exp(xx, 2, rz_method=rotate)
    second = pauli_exp(zx, 2, rz_method=rotate)

    @guppy
    @no_type_check
    def main() -> None:
        qs = qarray(2)
        first(qs, angle(theta))
        second(qs, angle(theta))
        state_result("result_state", qs)
        discard_array(qs)

    # Each attempt measures three comparison bits, one workspace bit and one AND.
    success = [False] * 5
    failure = [*success[:-1], True]
    replay = QuantumReplay(
        simulator=Quest(),
        measurements=[success + failure + success],
        resume_with_measurement=False,
    )
    shot = main.emulator(6).with_simulator(replay).run().results[0]
    assert [v for name, v in shot.entries if name == "attempts"] == [1, 2]
    state = Quest.extract_states_dict(shot.entries)["result_state"].get_single_state()
    expected = pauli_exp_matrix(zx, 2, theta) @ pauli_exp_matrix(xx, 2, theta)[:, 0]
    assert_allclose_ignorephase(state, expected)


def pauli_exp_test_fn(
    paulis: zqo.String, n_state_qubits: int, cx_ladder: type[Ladder]
) -> None:
    """Test the pauli exponential comparator rz implementation."""
    epsilon = 0.001
    rus_rz = comparator_based_rz_cascade(epsilon)

    pauli_g = pauli_exp(paulis, n_state_qubits, cx_ladder, rus_rz)

    theta = 0.7

    @guppy
    @no_type_check
    def main() -> None:
        state_qreg = qarray(comptime(n_state_qubits))
        transversal(h, state_qreg)
        pauli_g(state_qreg, angle(comptime(theta)))
        state_result("result_state", state_qreg)
        discard_array(state_qreg)

    n_rz_ancillas = n_comparator_based_rz_cascade_ancillas(epsilon)
    n_sim_qubits = n_state_qubits + n_rz_ancillas

    em_result = main.emulator(n_sim_qubits).with_seed(1).run()
    states = Quest.extract_states_dict(em_result.results[0])
    guppy_sv = states["result_state"].get_single_state()

    # TOO slow
    # guppy_sv = get_statevector(main, n_state_qubits+n_rus_qubits)

    pauli_mat = paulis.to_sparse_matrix(True).todense()
    u_mat = expm(-1j * (0.5 * np.pi * (theta)) * pauli_mat)
    h_state = (1 / np.sqrt(2**n_state_qubits)) * np.ones(2**n_state_qubits)
    numpy_sv = u_mat @ h_state

    assert_allclose_ignorephase(numpy_sv, guppy_sv, threshold=epsilon)


@pytest.mark.parametrize(
    ("p_str", "n_state_qubits", "cx_ladder"),
    [
        (pauli_str, n_qubits, cx_method)
        for pauli_str in [
            "X0 Y1",
            "Y0 Z1",
            "Z0 X1",
            "X0 X1",
        ]
        for n_qubits in [2]
        for cx_method in [CXLadderLog]
    ],
)
def test_pauli_exp_2q(
    p_str: str,
    n_state_qubits: int,
    cx_ladder: type[Ladder],
) -> None:
    """Test 2-qubit pauli exponentials over various pauli strings and methods."""
    paulis = zqo.String.from_str(p_str, n_state_qubits)
    pauli_exp_test_fn(paulis, n_state_qubits, cx_ladder)
