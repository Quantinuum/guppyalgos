"""Tests for single-qubit rotation algorithm."""

from math import atan, ceil, log2, pi
from typing import no_type_check

import numpy as np
import pytest
from guppylang import comptime, guppy
from guppylang.std.angles import angle
from guppylang.std.builtins import array, control, output
from guppylang.std.debug import state_output
from guppylang.std.quantum import discard, h, qubit, toffoli
from selene_sim import QuantumReplay, Quest

from guppyalgos.primitives.rotations import (
    ComparatorBasedRz,
    ConstantComparatorCascade,
    comparator_based_rz_cascade,
    n_comparator_based_rz_cascade_ancillas,
    n_constant_comparator_cascade_ancillas,
)
from guppyalgos.testing import assert_unitary_modifiers


def test_comparator_rz_modifiers() -> None:
    """Check all four rotation modifiers with immediate RUS success."""
    epsilon = 0.25
    theta = 1 + 4 * atan(0.5) / pi
    rotate = comparator_based_rz_cascade(epsilon, max_attempts=2)
    ancillas = n_comparator_based_rz_cascade_ancillas(epsilon)

    @guppy(unitary=True)
    @no_type_check
    def circuit(qs: array[qubit, 1]) -> None:
        rotate(qs[0], angle(theta))

    def replay(mode: str) -> QuantumReplay:
        # At this angle each rotation uncomputes one temporary AND.
        controlled = mode in ("Control", "Controlled dagger")
        n = 1 + ceil(log2((2 if controlled else 1) / epsilon))
        measurements = n + n_constant_comparator_cascade_ancillas(n) + 1
        if controlled:
            measurements *= 2
        return QuantumReplay(
            simulator=Quest(),
            resume_with_measurement=False,
            measurements=[[False] * measurements],
        )

    expected = np.diag(np.exp(0.5j * pi * theta * np.array([-1, 1])))
    assert_unitary_modifiers(
        circuit,
        1,
        expected_unitary=expected,
        n_extra_qubits=ancillas,
        simulator=replay,
        threshold=epsilon,
    )


def test_comparator_rz_rounded_endpoint() -> None:
    """Both half-rotations round to S, so no RUS attempts are needed."""
    rotate = comparator_based_rz_cascade(0.25, max_attempts=0)
    theta = (pi - 0.01) / pi

    @guppy(unitary=True)
    @no_type_check
    def circuit(qs: array[qubit, 1]) -> None:
        rotate(qs[0], angle(theta))

    assert_unitary_modifiers(circuit, 1, expected_unitary=np.diag([-1j, 1j]))


def test_comparator_rz_control_superposition() -> None:
    """Check that retries in either half-rotation preserve the control's phase."""
    epsilon = 0.25
    theta = 1 + 4 * atan(0.5) / pi
    rotate = comparator_based_rz_cascade(epsilon, max_attempts=2)
    ancillas = n_comparator_based_rz_cascade_ancillas(epsilon)
    n = 1 + ceil(log2(2 / epsilon))
    workspace = n_constant_comparator_cascade_ancillas(n)
    expected_phase = np.exp(-0.5j * pi * theta)

    @guppy
    @no_type_check
    def superposition() -> None:
        flag = qubit()
        target = qubit()
        h(flag)
        with control(flag):
            rotate(target, angle(theta))
        state_output("flag", flag)
        discard(target)
        discard(flag)

    success = [False] * (n + 2 * workspace - 1)
    failure = [*success[:-1], True]
    retry = failure + success

    # Map the attempts in each half-rotation to its replay sequence.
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
    emulator = superposition.emulator(2 + ancillas).with_simulator(replay)
    shots = emulator.with_shots(len(cases)).run()
    for shot, expected_attempts in zip(shots.results, cases, strict=True):
        attempts = tuple(value for name, value in shot.entries if name == "attempts")
        assert attempts == expected_attempts
        flag = Quest.extract_states_dict(shot.entries)["flag"].get_single_state()
        np.testing.assert_allclose(flag[1] / flag[0], expected_phase)


@pytest.mark.parametrize("epsilon", [0.1, 0.01, 0.001])
def test_default_ancilla_count(epsilon: float) -> None:
    """Count the RUS register and default comparator workspace."""
    n = 1 + ceil(log2(2 / epsilon))

    assert n_comparator_based_rz_cascade_ancillas(epsilon) == 2 * n - 2


@pytest.mark.parametrize(
    ("epsilon", "theta"),
    [
        (0.25, pi / 2 - 0.1),  # Rounds to the endpoint at the full rotation width.
        (0.1, pi / 4),
        (0.01, 0.5),
        (0.01, 0.0),
        (0.01, pi / 2),
        (0.01, -3 * pi / 4),
    ],
)
def test_comparator_based_rz(
    epsilon: float,
    theta: float,
) -> None:
    """Test that Rz(theta) gate is approximated within error bound epsilon."""
    rz_fn = comparator_based_rz_cascade(epsilon)

    theta = theta / pi

    @guppy
    @no_type_check
    def test_circuit() -> None:
        target = qubit()
        h(target)
        rz_fn(target, angle(comptime(theta)))
        state_output("final", target)
        discard(target)

    # An uncontrolled rotation only needs the full-angle comparator width.
    n = 1 + ceil(log2(1 / epsilon))
    result = test_circuit.emulator(
        n + n_constant_comparator_cascade_ancillas(n) + 1
    ).run()
    states = Quest.extract_states_dict(result.results[0].entries)
    final_state = states["final"].get_single_state()
    theta_star = np.angle(final_state[1] / final_state[0]) / np.pi
    angle_error = abs(np.angle(np.exp(1j * np.pi * (theta - theta_star))))

    assert angle_error < epsilon, (
        f"Angle error {angle_error:.6e} exceeds epsilon {epsilon}"
    )


@pytest.mark.parametrize("theta", [0.1, 0.3, 0.5, 0.9])
def test_comparator_based_rz_replay(theta: float) -> None:
    """Test the repeat-until-success while loop via replay simulation."""
    epsilon = 0.01
    n = 1 + ceil(log2(1 / epsilon))
    n_comparator_ancillas = n_constant_comparator_cascade_ancillas(n)

    @guppy
    @no_type_check
    def rz_fn(target: qubit, theta: angle) -> None:
        comparator = ConstantComparatorCascade[n, n_comparator_ancillas](
            toffoli, toffoli
        )
        rz = ComparatorBasedRz(comparator)
        rz.compose(target, theta, -1)

    theta = theta / pi  # scale theta to [0, pi]

    @guppy
    @no_type_check
    def circ_rus() -> None:
        target = qubit()
        h(target)
        rz_fn(target, angle(comptime(theta)))
        state_output("final", target)
        discard(target)

    n_shots = 5
    # attempts fail k times and then succeed
    fail = [False] * (2 * n - 3) + [True]
    desired_measurements = [fail * k + [False] * (2 * n - 2) for k in range(n_shots)]

    rus_replay_sim = QuantumReplay(simulator=Quest(), measurements=desired_measurements)
    em_result = (
        circ_rus.emulator(n + n_comparator_ancillas + 1)
        .with_simulator(rus_replay_sim)
        .with_shots(n_shots)
        .run()
    )
    for shot_result in em_result.results:
        states = Quest.extract_states_dict(shot_result.entries)
        final_state = states["final"].get_single_state()
        theta_star = np.angle(final_state[1] / final_state[0]) / np.pi
        angle_error = abs(np.angle(np.exp(1j * np.pi * (theta - theta_star))))
        assert angle_error < epsilon, (
            f"Angle error {angle_error:.6e} exceeds epsilon {epsilon}"
        )


def test_comparator_based_rz_max_attempts() -> None:
    """Test that a shot exits once ``max_attempts`` attempts have failed."""
    epsilon = 0.01
    max_attempts = 3
    n = 1 + ceil(log2(1 / epsilon))
    n_comparator_ancillas = n_constant_comparator_cascade_ancillas(n)

    @guppy
    @no_type_check
    def circ_rus() -> None:
        comparator = ConstantComparatorCascade[n, n_comparator_ancillas](
            toffoli, toffoli
        )
        rz = ComparatorBasedRz(comparator)
        target = qubit()
        h(target)
        rz.compose(target, angle(0.1), comptime(max_attempts))
        output("done", True)
        discard(target)

    fail = [False] * (2 * n - 3) + [True]
    success = [False] * (2 * n - 2)
    desired_measurements = [
        fail * (max_attempts - 1) + success,
        fail * max_attempts,
        success,
    ]

    rus_replay_sim = QuantumReplay(simulator=Quest(), measurements=desired_measurements)
    em_result = (
        circ_rus.emulator(n + n_comparator_ancillas + 1)
        .with_simulator(rus_replay_sim)
        .with_shots(len(desired_measurements))
        .run()
    )

    assert [shot.entries for shot in em_result.results] == [
        [("attempts", max_attempts), ("done", 1)],
        [("exit: ComparatorBasedRz reached max_attempts without success", 1)],
        [("attempts", 1), ("done", 1)],
    ]
