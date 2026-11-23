"""Pauli exponential and modifier tests."""

from typing import no_type_check

import numpy as np
import pytest
import zixy.qubit.operator as zqo
from guppylang import guppy
from guppylang.std.angles import angle
from guppylang.std.builtins import array, control
from guppylang.std.quantum import qubit

from guppyalgos.primitives.pauli.pauli_exp import pauli_exp
from guppyalgos.primitives.subroutines.ladders import CXLadderLinear, CXLadderLog
from guppyalgos.testing import assert_unitary_modifiers
from tests.primitives.pauli.pauli_exp.pauli_exp_helpers import pauli_exp_matrix


@pytest.mark.parametrize(
    ("paulis", "width", "ladder"),
    [
        ("Z0", 1, CXLadderLog),
        ("X0 Y1", 2, CXLadderLinear),
        ("Z0 Z1", 2, CXLadderLinear),
        ("I0 X1", 2, CXLadderLinear),
        ("Y0 I1", 2, CXLadderLinear),
        ("X0 Y1", 3, CXLadderLinear),
        ("Z0 Z1", 3, CXLadderLinear),
        ("I0 X1", 3, CXLadderLinear),
        ("Y0 I1", 3, CXLadderLinear),
        ("X0 Y1 Z2", 3, CXLadderLinear),
        ("Y0 Y1 Y2", 3, CXLadderLinear),
        ("I0 X1 Y2", 3, CXLadderLinear),
        ("Y0 I1 X2", 3, CXLadderLinear),
        ("Y0 X2", 3, CXLadderLog),
        ("X0 Y1 Z2 Y3", 4, CXLadderLinear),
    ],
)
def test_pauli_exp_modifiers(
    paulis: str, width: int, ladder: type[CXLadderLinear] | type[CXLadderLog]
) -> None:
    """Check all modes against the matrix exponential, including sparse supports."""
    pauli = zqo.String.from_str(paulis, width)
    exponential = pauli_exp(pauli, width, ladder)
    theta = 0.7

    @guppy(unitary=True)
    @no_type_check
    def circuit(qs: array[qubit, width]) -> None:
        exponential(qs, angle(theta))

    assert_unitary_modifiers(
        circuit, width, expected_unitary=pauli_exp_matrix(pauli, width, theta)
    )


def test_pauli_exp_nested_control() -> None:
    """Check that controlling a controlled Pauli exponential activates both controls."""
    pauli = zqo.String.from_str("Y0 X1", 2)
    theta = -0.19
    exponential = pauli_exp(pauli, 2)

    @guppy(unitary=True)
    @no_type_check
    def apply_controlled(flag: qubit, targets: array[qubit, 2]) -> None:
        with control(flag):
            exponential(targets, angle(theta))

    @guppy.comptime(unitary=True)
    @no_type_check
    def circuit(qs: array[qubit, 3]) -> None:
        apply_controlled(qs[0], [qs[1], qs[2]])

    expected = np.eye(8, dtype=complex)
    expected[4:, 4:] = pauli_exp_matrix(pauli, 2, theta)
    assert_unitary_modifiers(circuit, 3, expected_unitary=expected)


@pytest.mark.parametrize("width", [1, 2], ids=["z0-x0", "zz-xx"])
def test_mixed_pauli_exponentials(width: int) -> None:
    """Preserve distinct same-width Pauli callbacks under modifiers."""
    z_term = zqo.String.from_str(" ".join(f"Z{i}" for i in range(width)), width)
    x_term = zqo.String.from_str(" ".join(f"X{i}" for i in range(width)), width)
    z_exp = pauli_exp(z_term, width)
    x_exp = pauli_exp(x_term, width)
    theta = 1.0

    @guppy(unitary=True)
    @no_type_check
    def circuit(qs: array[qubit, width]) -> None:
        z_exp(qs, angle(theta))
        x_exp(qs, angle(theta))

    expected = pauli_exp_matrix(x_term, width, theta) @ pauli_exp_matrix(
        z_term, width, theta
    )
    assert_unitary_modifiers(circuit, width, expected_unitary=expected)


def test_pauli_exp_invalid_pauli() -> None:
    """Reject an all-identity Pauli string."""
    pauli = zqo.String.from_str("I0 I1 I2", 3)
    with pytest.raises(
        ValueError,
        match="Pauli exponential requires at least 1 non-identity Pauli operators",
    ):
        pauli_exp(pauli, 3)
