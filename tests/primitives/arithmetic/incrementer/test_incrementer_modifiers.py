"""Check incrementer modifiers against independent modular arithmetic."""

from typing import no_type_check

import numpy as np
import pytest
from guppylang import guppy
from guppylang.defs import GuppyFunctionDefinition
from guppylang.std.builtins import array, control, dagger
from guppylang.std.debug import state_output
from guppylang.std.quantum import cx, discard_array, h, qubit, t
from selene_sim import QuantumReplay, Quest

from guppyalgos.primitives.arithmetic.incrementer.incrementer_cca import (
    cca_incrementer,
    required_clean_ancillas,
)
from guppyalgos.primitives.arithmetic.incrementer.linear_depth_incrementer import (
    linear_depth_incrementer,
)
from guppyalgos.testing import (
    Endianness,
    _statevector_with_zeroed_ancilla,
    assert_allclose_ignorephase,
    assert_unitary_modifiers,
)
from guppyalgos.utils import qarray
from guppyalgos.utils.guppy.array import join_arrays


@pytest.mark.parametrize("num_bits", [1, 2, 3])
@pytest.mark.parametrize("operation", [linear_depth_incrementer, cca_incrementer])
def test_incrementer_modifiers(
    operation: GuppyFunctionDefinition, num_bits: int
) -> None:
    """Check all public modes, overflow, and the one- and two-bit fast paths."""

    @guppy(unitary=True)
    @no_type_check
    def circuit(qs: array[qubit, num_bits]) -> None:
        operation(qs)

    expected = np.roll(np.eye(2**num_bits), 1, axis=0)
    assert_unitary_modifiers(
        circuit,
        num_bits,
        expected_unitary=expected,
        endianness=Endianness.LITTLE,
        n_extra_qubits=num_bits,
    )


@pytest.mark.parametrize("max_value", [0, 1, 3, 6, 15])
def test_bounded_incrementer_modifiers(max_value: int) -> None:
    """All modes preserve high bits and wrap within the selected active width."""
    num_bits = 4
    modulus = 1 << min(num_bits, (max_value + 1).bit_length())

    @guppy(unitary=True)
    @no_type_check
    def circuit(qs: array[qubit, num_bits]) -> None:
        linear_depth_incrementer(qs, max_value)

    expected = np.zeros((2**num_bits, 2**num_bits))
    for value in range(2**num_bits):
        result = value // modulus * modulus + (value + 1) % modulus
        expected[result, value] = 1
    assert_unitary_modifiers(
        circuit,
        num_bits,
        expected_unitary=expected,
        endianness=Endianness.LITTLE,
        n_extra_qubits=num_bits,
    )
