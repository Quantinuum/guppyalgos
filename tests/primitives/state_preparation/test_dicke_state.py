"""Tests for the Dicke state preparation."""

from __future__ import annotations

import math
from itertools import combinations
from typing import no_type_check

import numpy as np
import pytest
from guppylang import guppy
from guppylang.std.builtins import array
from guppylang.std.debug import state_result
from guppylang.std.quantum import discard_array, qubit

from guppyalgos.primitives.state_preparation.dicke_state import dicke_nk
from guppyalgos.testing import (
    assert_allclose_ignorephase,
    assert_unitary_modifiers,
    get_statevector,
)
from guppyalgos.utils import qarray


def get_dicke_state(n, k):
    """Generate the Dicke state |D_k^(n)> as a numpy array."""
    if k < 0 or k > n:
        raise ValueError(f"k must be between 0 and {n}, got {k}")

    dim = 2**n
    state = np.zeros(dim, dtype=complex)

    ones_positions = combinations(range(n), k)
    norm = 1.0 / np.sqrt(math.comb(n, k))

    for positions in ones_positions:
        bits = ["0"] * n
        for pos in positions:
            bits[pos] = "1"
        binary_str = "".join(bits)

        index = int(binary_str, 2)
        state[index] = norm

    return state


def get_dicke_unitary(n: int, k: int) -> np.ndarray:
    """Build the Dicke preparation matrix from basis-state splits."""
    basis = np.arange(2**n)
    flip_mask = ((1 << k) - 1) << (n - k)
    expected = np.eye(2**n, dtype=complex)[:, basis ^ flip_mask]

    for width in range(n, 1, -1):
        leading_bit = 1 << (width - 1)
        for offset in range(1, min(k, width - 1) + 1):
            target_bit = leading_bit >> offset
            required_bits = leading_bit
            if offset > 1:
                required_bits |= target_bit << 1
            first_rows = basis[(basis & (required_bits | target_bit)) == required_bits]
            retained = offset / width
            cosine, sine = np.sqrt(retained), np.sqrt(1 - retained)
            rotation = np.array([[cosine, -sine], [sine, cosine]])
            for first in first_rows:
                pair = [first, first ^ (leading_bit | target_bit)]
                expected[pair] = rotation @ expected[pair]
    return expected


@pytest.mark.parametrize("n_qubits", [4, 5, 6, 7, 8])
@pytest.mark.parametrize("k", [0, 1, 2, 3, 4])
@no_type_check
def test_dicke_state_statevector(n_qubits: int, k: int) -> None:
    """Test that dicke_nk produces the statevector for the given Dicke state."""

    @guppy
    def main() -> None:
        qs = qarray(n_qubits)
        dicke_nk(qs, k)
        state_result("result_state", qs)
        discard_array(qs)

    simulated = get_statevector(main, n_qubits)
    expected = get_dicke_state(n_qubits, k)
    assert_allclose_ignorephase(simulated, expected)


@pytest.mark.parametrize(("n_qubits", "k"), [(3, 0), (3, 1), (3, 2), (4, 2), (4, 4)])
@no_type_check
def test_dicke_modifiers(n_qubits: int, k: int) -> None:
    """Check the full operation and its modifiers for several split schedules."""

    @guppy(unitary=True)
    def prepare(qs: array[qubit, n_qubits]) -> None:
        dicke_nk(qs, k)

    assert_unitary_modifiers(
        prepare,
        n_qubits,
        expected_unitary=get_dicke_unitary(n_qubits, k),
        n_extra_qubits=2,
    )
