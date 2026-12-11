"""Tests for quantum comparators."""

from collections.abc import Callable
from typing import no_type_check

import numpy as np
import pytest
from guppylang import guppy
from guppylang.defs import GuppyFunctionDefinition
from guppylang.std.builtins import array, control, dagger, nat
from guppylang.std.debug import state_output
from guppylang.std.quantum import discard, discard_array, h, qubit, x
from guppylang_internals.error import GuppyError
from selene_sim import Quest

from guppyalgos.primitives.arithmetic.comparator import (
    comparator_ripple_cuccaro,
    comparator_ripple_gidney,
    comparator_vandaele,
    partial_comparator_ripple_cuccaro,
)
from guppyalgos.primitives.utilities.gates import apply_bitstring
from guppyalgos.testing import (
    Endianness,
    assert_allclose_ignorephase,
    assert_unitary_modifiers,
    project_state_onto_bitstring,
    switch_endianness,
)
from guppyalgos.utils import int_to_bits, qarray
from guppyalgos.utils.guppy.unsafe_borrow import (
    _unsafe_array_borrow_slice,
    _unsafe_array_unborrow_slice,
)


@pytest.mark.parametrize(
    ("n", "a", "b"),
    [
        (1, 0, 0),
        (1, 0, 1),
        (1, 1, 0),
        (2, 0, 0),
        (2, 1, 2),
        (2, 3, 1),
        (3, 0, 7),
        (3, 2, 5),
        (3, 6, 1),
        (4, 3, 3),
        (4, 4, 11),
        (5, 5, 6),
        (5, 12, 3),
        (6, 5, 18),
        (7, 5, 100),
    ],
)
@pytest.mark.parametrize(
    ("make_comparator", "num_ancilla_fn"),
    [
        (lambda n: comparator_ripple_cuccaro, lambda n: 1),
        (lambda n: comparator_ripple_gidney, lambda n: n),
        (comparator_vandaele, lambda n: 0),
    ],
    ids=["ripple_cuccaro", "ripple_gidney", "vandaele"],
)
@pytest.mark.symbolic_alternative
def test_compare(
    n: int,
    a: int,
    b: int,
    make_comparator: Callable[[int], GuppyFunctionDefinition],
    num_ancilla_fn: Callable[[int], int],
) -> None:
    """Test compare circuits against the classical comparison."""
    comparator = make_comparator(n)
    n_qubits = 2 * n + 1 + num_ancilla_fn(n)

    a_bits = int_to_bits(a, n)
    b_bits = int_to_bits(b, n)
    c = a < b

    @guppy
    @no_type_check
    def main() -> None:
        """Run the main test function."""
        a_reg = qarray(n)
        b_reg = qarray(n)
        comp = qubit()

        apply_bitstring(a_reg, a_bits)
        apply_bitstring(b_reg, b_bits)

        comparator(a_reg, b_reg, comp)

        state_output("a", a_reg)
        state_output("b", b_reg)
        state_output("comp", comp)

        discard_array(a_reg)
        discard_array(b_reg)
        discard(comp)

    statevector = main.emulator(n_qubits=n_qubits).with_seed(42).run()
    states = Quest.extract_states_dict(statevector.results[0].entries)

    comp_state = states["comp"].get_single_state()
    assert comp_state[int(c)] == 1

    a_state = project_state_onto_bitstring(states["a"], a_bits)
    assert np.allclose(a_state.probability, 1.0)

    b_state = project_state_onto_bitstring(states["b"], b_bits)
    assert np.allclose(b_state.probability, 1.0)


@pytest.mark.parametrize(
    ("n", "a", "b"),
    [
        (2, 0, 0),
        (2, 1, 2),
        (2, 3, 1),
        (3, 0, 7),
        (3, 2, 5),
        (3, 6, 1),
        (4, 3, 3),
        (4, 4, 11),
        (5, 5, 6),
        (5, 12, 3),
        (6, 5, 18),
        (7, 5, 100),
    ],
)
@pytest.mark.symbolic_alternative
def test_partial_compare(n: int, a: int, b: int) -> None:
    """Test partial ripple carry compare circuit."""
    n_qubits = 2 * (n + 1) + 1

    a_bits = int_to_bits(a, n)
    b_bits = int_to_bits(b, n)
    c = a < b

    @guppy
    @no_type_check
    def main() -> None:
        """Run the main test function."""
        a_reg = qarray(n)
        b_reg = qarray(n)
        comp = qubit()

        apply_bitstring(a_reg, a_bits)
        apply_bitstring(b_reg, b_bits)

        ancilla = qubit()

        partial_comparator_ripple_cuccaro(a_reg, b_reg, comp, ancilla, False, True)
        state_output("comp", comp)

        partial_comparator_ripple_cuccaro(a_reg, b_reg, comp, ancilla, True, True)

        state_output("a_restored", a_reg)
        state_output("b_restored", b_reg)
        state_output("comp_uncomputed", comp)

        discard(ancilla)
        discard_array(a_reg)
        discard_array(b_reg)
        discard(comp)

    statevector = main.emulator(n_qubits=n_qubits).with_seed(42).run()
    states = Quest.extract_states_dict(statevector.results[0].entries)

    comp_state = states["comp"].get_single_state()
    assert comp_state[int(c)] == 1

    a_restored = project_state_onto_bitstring(states["a_restored"], a_bits)
    assert np.allclose(a_restored.probability, 1.0)

    b_restored = project_state_onto_bitstring(states["b_restored"], b_bits)
    assert np.allclose(b_restored.probability, 1.0)


def test_comparator_ripple_gidney_superposition_phase_kickback() -> None:
    """Verify relative phase kickback on superposition inputs under MBU cleanup."""
    n = 3
    threshold = 5
    b_bits = int_to_bits(threshold, n)
    n_qubits = 3 * n + 1

    @guppy
    @no_type_check
    def main() -> None:
        a_reg = qarray(n)
        b_reg = qarray(n)
        target = qubit()

        for i in range(n):
            h(a_reg[i])
        apply_bitstring(b_reg, b_bits)
        x(target)
        h(target)

        comparator_ripple_gidney(a_reg, b_reg, target)

        h(target)
        x(target)

        state_output("a", a_reg)
        state_output("b", b_reg)
        state_output("target", target)

        discard_array(a_reg)
        discard_array(b_reg)
        discard(target)

    shots = main.emulator(n_qubits=n_qubits).with_shots(8).with_seed(42).run()
    expected_sv = np.array(
        [-1.0 if a < threshold else 1.0 for a in range(1 << n)],
        dtype=np.complex128,
    ) / np.sqrt(1 << n)

    for shot in shots.results:
        states = Quest.extract_states_dict(shot.entries)

        assert np.allclose(states["target"].get_single_state(), [1.0, 0.0])
        b_state = project_state_onto_bitstring(states["b"], b_bits)
        assert np.allclose(b_state.probability, 1.0)

        a_sv = switch_endianness(states["a"].get_single_state())
        assert_allclose_ignorephase(a_sv, expected_sv, threshold=1e-7)


@pytest.mark.parametrize("n", [1, 2])
def test_comparator_ripple_gidney_unitary_modifiers(n: int) -> None:
    """Check forward, dagger, control, and controlled-dagger against exact unitary."""
    n_state = 2 * n + 1

    # Adapt the separate (a, b, target) registers for assert_unitary_modifiers.
    @guppy.unitary
    class _flat_comparator:
        @guppy
        @no_type_check
        def __call__(qs: array[qubit, n_state]) -> None:
            a_reg, b_reg, target = _unsafe_array_borrow_slice(qs, n, n, 1)
            comparator_ripple_gidney(a_reg, b_reg, target[0])
            _unsafe_array_unborrow_slice(qs, a_reg, b_reg, target)

        @guppy
        @no_type_check
        def daggered(qs: array[qubit, n_state]) -> None:
            a_reg, b_reg, target = _unsafe_array_borrow_slice(qs, n, n, 1)
            with dagger:
                comparator_ripple_gidney(a_reg, b_reg, target[0])
            _unsafe_array_unborrow_slice(qs, a_reg, b_reg, target)

        @guppy
        @no_type_check
        def controlled[k: nat](
            qs: array[qubit, n_state], controls: array[qubit, k]
        ) -> None:
            a_reg, b_reg, target = _unsafe_array_borrow_slice(qs, n, n, 1)
            with control(controls):
                comparator_ripple_gidney(a_reg, b_reg, target[0])
            _unsafe_array_unborrow_slice(qs, a_reg, b_reg, target)

        @guppy
        @no_type_check
        def ctrl_daggered[k: nat](
            qs: array[qubit, n_state], controls: array[qubit, k]
        ) -> None:
            a_reg, b_reg, target = _unsafe_array_borrow_slice(qs, n, n, 1)
            with control(controls), dagger:
                comparator_ripple_gidney(a_reg, b_reg, target[0])
            _unsafe_array_unborrow_slice(qs, a_reg, b_reg, target)

    expected = np.zeros((1 << n_state, 1 << n_state), dtype=np.complex128)
    mask = (1 << n) - 1
    for idx in range(1 << n_state):
        a_val = idx & mask
        b_val = (idx >> n) & mask
        z_val = (idx >> (2 * n)) & 1
        out_z = z_val ^ int(a_val < b_val)
        out_idx = a_val | (b_val << n) | (out_z << (2 * n))
        expected[out_idx, idx] = 1.0

    assert_unitary_modifiers(
        _flat_comparator,
        n_state,
        expected_unitary=expected,
        endianness=Endianness.LITTLE,
        n_extra_qubits=n + 1,
    )


@pytest.mark.parametrize("use_dagger", [False, True])
def test_comparator_ripple_gidney_multi_controlled_coherent(use_dagger: bool) -> None:
    """Verify coherent multi-control and dagger phase kickback over MBU shots."""
    n = 3
    n_controls = 2
    threshold = 5
    b_bits = int_to_bits(threshold, n)
    n_joint = n_controls + n
    # Qubits: joint (2 + n) + b_reg (n) + target (1) + ancillas (n + 2) = 3n + 5.
    n_qubits = 3 * n + 5

    @guppy
    @no_type_check
    def main() -> None:
        joint = qarray(n_joint)
        b_reg = qarray(n)
        target = qubit()

        for i in range(n_joint):
            h(joint[i])
        apply_bitstring(b_reg, b_bits)
        x(target)
        h(target)

        ctrls, a_reg, rest = _unsafe_array_borrow_slice(joint, n_controls, n, 0)
        with control(ctrls):
            if use_dagger:
                with dagger:
                    comparator_ripple_gidney(a_reg, b_reg, target)
            else:
                comparator_ripple_gidney(a_reg, b_reg, target)
        _unsafe_array_unborrow_slice(joint, ctrls, a_reg, rest)

        h(target)
        x(target)

        state_output("joint", joint)
        state_output("b", b_reg)
        state_output("target", target)

        discard_array(joint)
        discard_array(b_reg)
        discard(target)

    shots = main.emulator(n_qubits=n_qubits).with_shots(8).with_seed(42).run()
    ctrl_mask = (1 << n_controls) - 1
    expected_sv = np.array(
        [
            -1.0
            if (idx & ctrl_mask) == ctrl_mask and (idx >> n_controls) < threshold
            else 1.0
            for idx in range(1 << n_joint)
        ],
        dtype=np.complex128,
    ) / np.sqrt(1 << n_joint)

    for shot in shots.results:
        states = Quest.extract_states_dict(shot.entries)

        assert np.allclose(states["target"].get_single_state(), [1.0, 0.0])
        b_state = project_state_onto_bitstring(states["b"], b_bits)
        assert np.allclose(b_state.probability, 1.0)

        joint_sv = switch_endianness(states["joint"].get_single_state())
        assert_allclose_ignorephase(joint_sv, expected_sv, threshold=1e-7)


def test_comparator_ripple_gidney_zero_width_rejected() -> None:
    """Verify that zero-bit comparison fails cleanly at compile time."""

    @guppy
    @no_type_check
    def main() -> None:
        a_reg = qarray(0)
        b_reg = qarray(0)
        target = qubit()
        comparator_ripple_gidney(a_reg, b_reg, target)
        discard_array(a_reg)
        discard_array(b_reg)
        discard(target)

    with pytest.raises(GuppyError, match="at least one bit"):
        main.emulator(n_qubits=1).run()
