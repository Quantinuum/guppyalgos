"""Tests for the Dicke state preparation."""

from __future__ import annotations

from typing import no_type_check

import numpy as np
import math
from itertools import combinations
import pytest
from guppylang import guppy
from guppylang.std.builtins import array
from guppylang.std.debug import state_result
from guppylang.std.quantum import discard_array, qubit

from guppyalgos.primitives.state_preparation.dicke_state import dicke_nk
from guppyalgos.utils import qarray
from guppyalgos.testing import (
    assert_allclose_ignorephase,
    assert_unitary_modifiers,
    get_statevector,
)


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


@no_type_check
def test_dicke_modifiers() -> None:
    """Check the full three-qubit operation, including both kinds of split."""

    @guppy(unitary=True)
    def prepare(qs: array[qubit, 3]) -> None:
        dicke_nk(qs, 2)

    # Flip the first two bits, then rotate pairs of basis states in each
    # split. The squared amplitude retained by each split is l / m.
    expected = np.eye(8, dtype=complex)[:, np.arange(8) ^ 0b110]
    for first, second, retained in (
        (0b100, 0b010, 1 / 3),
        (0b101, 0b011, 1 / 3),
        (0b110, 0b011, 2 / 3),
        (0b010, 0b001, 1 / 2),
        (0b110, 0b101, 1 / 2),
    ):
        c, s = np.sqrt(retained), np.sqrt(1 - retained)
        pair = [first, second]
        expected[pair] = np.array([[c, -s], [s, c]]) @ expected[pair]

    assert_unitary_modifiers(prepare, 3, expected_unitary=expected, n_extra_qubits=2)
