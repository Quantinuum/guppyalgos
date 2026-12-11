"""Exact QPE tests using controlled Rz as the toy oracle."""

from typing import no_type_check

import numpy as np
import pytest
from guppylang import guppy
from guppylang.std.angles import angle
from guppylang.std.builtins import array
from guppylang.std.quantum import crz, qubit
from hugr.qsystem.result import QsysResult
from selene_sim import Quest

from guppyalgos.algorithms.phase_estimation import qpe
from guppyalgos.testing import (
    Endianness,
    assert_allclose_ignorephase,
    assert_unitary_modifiers,
)
from guppyalgos.utils import binary_fraction, phase_distance_mod_2
from tests.algorithms.phase_estimation.qpe_test_helpers import (
    exact_kickback_density_matrix,
    exact_kickback_state,
    is_exactly_expressible,
    make_ry_state,
    make_rz_power_oracle,
    make_simple_qpe_kickback_program,
    make_simple_qpe_program,
    make_simple_qpe_reversibility_program,
    numpy_uniform,
    ry_state_probabilities,
)


@no_type_check
def test_qpe_modifiers() -> None:
    """Check exact phases for QPE and all three modifier modes."""
    rotation = 0.37

    @guppy(unitary=True)
    def power_oracle(flag: qubit, target: qubit, power: int) -> None:
        crz(flag, target, angle(rotation * power))

    @guppy(unitary=True)
    def estimate(phase: array[qubit, 2], target: qubit) -> None:
        qpe(phase, target, power_oracle)

    @guppy.comptime(unitary=True)
    def circuit(qs: array[qubit, 3]) -> None:
        estimate([qs[0], qs[1]], qs[2])

    phase_indices = np.arange(4)
    inverse_fourier = (
        np.exp(-2j * np.pi * np.outer(phase_indices, phase_indices) / 4) / 2
    )
    state_signs = np.repeat([-1, 1], 4)
    powers = np.tile(phase_indices, 2)
    kickback = np.diag(np.exp(0.5j * np.pi * rotation * powers * state_signs))
    expected = np.kron(np.eye(2), inverse_fourier) @ kickback

    assert_unitary_modifiers(
        circuit,
        3,
        expected_unitary=expected,
        endianness=Endianness.LITTLE,
        n_extra_qubits=1,
    )


@pytest.mark.parametrize("n_ancilla", [1, 3, 4])
@pytest.mark.parametrize("phi", [0.25, -0.75, 0.33])
@pytest.mark.parametrize("eigenmix", [0, -0.33, 0.5])
def test_power_oracle_qpe(n_ancilla: int, phi: float, eigenmix: float) -> None:
    """Test QPE with an Rz(phi) Hamiltonian.

    A CRz gate encodes binary powers of phi. The system register is prepared in
    a superposition of the computational-basis eigenstates |0> and |1> using
    ``eigenmix``. Dyadic phases with respect to the ancilla count are exactly
    expressible.
    """
    state_preparation = make_ry_state(float(eigenmix))
    power_oracle = make_rz_power_oracle(phi)
    abstract_canonical_qpe = make_simple_qpe_program(
        n_ancilla, state_preparation, power_oracle
    )

    n_shots = 1

    sim_result = (
        abstract_canonical_qpe.emulator(n_qubits=n_ancilla + 1)
        .with_seed(5)
        .with_shots(n_shots)
        .run()
    )

    states = Quest.extract_states_dict(QsysResult(sim_result).results[0].entries)
    raw_bitstring = sim_result.results[0].as_dict()["qpe_bitstring"]
    assert isinstance(raw_bitstring, list)
    bitstring = tuple(bool(bit) for bit in raw_bitstring)
    measured_phase = binary_fraction(bitstring)
    ground_prob, excited_prob = ry_state_probabilities(eigenmix)

    if is_exactly_expressible(phi, n_ancilla):
        expected_phases = []
        if not np.isclose(ground_prob, 0.0):
            expected_phases.append(float(np.mod(phi, 2)))
        if not np.isclose(excited_prob, 0.0):
            expected_phases.append(float(np.mod(-phi, 2)))
        assert any(
            np.isclose(phase_distance_mod_2(measured_phase, expected_phase), 0.0)
            for expected_phase in expected_phases
        )

    uniform_state_result = (
        states["phase_uniform_check"].get_state_vector_distribution()[0].state
    )
    kickback_state_probabilities = [
        measurable.probability
        for measurable in states["kickback_register"].get_state_vector_distribution()
    ]
    post_qpe_probabilities = [
        measurable.probability
        for measurable in states["qpe_register"].get_state_vector_distribution()
    ]

    assert_allclose_ignorephase(uniform_state_result, numpy_uniform(n_ancilla))

    assert 0 < len(kickback_state_probabilities) < 3
    assert 0 < len(post_qpe_probabilities) < 3

    if is_exactly_expressible(phi, n_ancilla):
        # For exactly representable phases, QPE preserves the system-component
        # weights exactly. Compare the nonzero probabilities as an unordered set
        # because the simulator does not guarantee the returned component order.
        expected_component_probabilities = sorted(
            probability
            for probability in ry_state_probabilities(eigenmix)
            if not np.isclose(probability, 0.0)
        )
        assert np.allclose(
            sorted(kickback_state_probabilities), expected_component_probabilities
        )
        assert np.allclose(
            sorted(post_qpe_probabilities), expected_component_probabilities
        )


@pytest.mark.parametrize("n_ancilla", [3])
@pytest.mark.parametrize("phi", [0.25, -0.75])
@pytest.mark.parametrize("eigenmix", [0, -0.33])
def test_reversibility_unitarity(n_ancilla: int, phi: float, eigenmix: float) -> None:
    """Check that QPE followed by inverse QPE restores both registers."""
    state_preparation = make_ry_state(float(eigenmix))
    power_oracle = make_rz_power_oracle(phi)
    abstract_canonical_qpe = make_simple_qpe_reversibility_program(
        n_ancilla,
        state_preparation,
        power_oracle,
    )

    n_shots = 1

    sim_result = (
        abstract_canonical_qpe.emulator(n_qubits=n_ancilla + 1)
        .with_seed(5)
        .with_shots(n_shots)
        .run()
    )

    states = Quest.extract_states_dict(QsysResult(sim_result).results[0].entries)

    uniform_state_result = (
        states["phase_uniform_check"].get_state_vector_distribution()[0].state
    )
    uniform_state_2_result = (
        states["phase_uniform_check_2"].get_state_vector_distribution()[0].state
    )
    assert np.allclose(uniform_state_result, uniform_state_2_result)

    unitary_regs_result = (
        states["unitary_regs_check"].get_state_vector_distribution()[0].state
    )
    unitary_regs_result_2 = (
        states["unitary_regs_check_2"].get_state_vector_distribution()[0].state
    )
    assert np.allclose(unitary_regs_result, unitary_regs_result_2)


@pytest.mark.parametrize("n_ancilla", [1, 3, 4])
@pytest.mark.parametrize("phi", [0.33, 0.2, -0.4])
@pytest.mark.parametrize("eigenmix", [0, -0.33, 0.5])
def test_kickback_register_matches_exact_numerics(
    n_ancilla: int, phi: float, eigenmix: float
) -> None:
    """Check the exact pre-IQFT kickback state, including superposition cases."""
    state_preparation = make_ry_state(float(eigenmix))
    power_oracle = make_rz_power_oracle(phi)
    abstract_kickback_state = make_simple_qpe_kickback_program(
        n_ancilla, state_preparation, power_oracle
    )

    sim_result = (
        abstract_kickback_state.emulator(n_qubits=n_ancilla + 1)
        .with_seed(5)
        .with_shots(1)
        .run()
    )

    states = Quest.extract_states_dict(QsysResult(sim_result).results[0].entries)

    kickback_register = states["kickback_register"]
    # This checks that tracing out the system register leaves the phase
    # register in the correct mixed density matrix for a superposition input.
    assert np.allclose(
        kickback_register.get_density_matrix(),
        exact_kickback_density_matrix(phi, n_ancilla, eigenmix),
    )

    ground_prob, excited_prob = ry_state_probabilities(eigenmix)
    if np.isclose(ground_prob, 1.0):
        assert_allclose_ignorephase(
            kickback_register.get_single_state(), exact_kickback_state(phi, n_ancilla)
        )
    elif np.isclose(excited_prob, 1.0):
        assert_allclose_ignorephase(
            kickback_register.get_single_state(), exact_kickback_state(-phi, n_ancilla)
        )
