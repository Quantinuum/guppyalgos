"""Tests for pauli utils."""

from typing import no_type_check

import numpy as np
import pytest
import zixy.qubit.operator as zqo
from guppylang import guppy
from guppylang.std.builtins import array
from guppylang.std.quantum import qubit

from guppyalgos.primitives.pauli import pauli_to_z_basis
from guppyalgos.testing import assert_unitary_modifiers


@pytest.mark.parametrize("paulis", ["X0 Y1", "Y0 I1", "Z0 I1"])
def test_pauli_to_z_basis_modifiers(paulis: str) -> None:
    """Check basis changes and all modifiers, including empty X/Y supports."""
    hadamard = np.array([[1, 1], [1, -1]], dtype=np.complex128) / np.sqrt(2)
    matrices = {
        "I": np.eye(2, dtype=np.complex128),
        "X": hadamard,
        "Y": hadamard @ np.diag([1, -1j]),
        "Z": np.eye(2, dtype=np.complex128),
    }
    pauli_string = zqo.String.from_str(paulis, 2)
    first, second = paulis.split()
    expected = np.kron(matrices[first[0]], matrices[second[0]])
    assert_unitary_modifiers(
        pauli_to_z_basis(pauli_string, 2), 2, expected_unitary=expected
    )


def test_composed_pauli_to_z_basis_modifiers() -> None:
    """Check composed modifiers for equal-size supports on different qubits."""
    xy_basis = pauli_to_z_basis(zqo.String.from_str("X0 Y1"), 2)
    yx_basis = pauli_to_z_basis(zqo.String.from_str("Y0 X1"), 2)

    @guppy(unitary=True)
    @no_type_check
    def change_basis(q: array[qubit, 2]) -> None:
        xy_basis(q)
        yx_basis(q)

    hadamard = np.array([[1, 1], [1, -1]]) / np.sqrt(2)
    y_to_z = hadamard @ np.diag([1, -1j])
    expected = np.kron(y_to_z @ hadamard, hadamard @ y_to_z)
    assert_unitary_modifiers(change_basis, 2, expected_unitary=expected)
