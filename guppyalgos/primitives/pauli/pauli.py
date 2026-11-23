"""Pauli utils for interfacing with zixy."""

from typing import no_type_check

import zixy.qubit.operator as zqo
from guppylang import guppy
from guppylang.defs import GuppyFunctionDefinition
from guppylang.std.angles import angle
from guppylang.std.builtins import Unitary, array, nat
from guppylang.std.quantum import cx, cy, cz, h, qubit, sdg, x, y, z

from guppyalgos.primitives.utilities.gates import apply_phase


def pauli_to_gate[n_q: nat](
    pauli_string: zqo.String, size: int
) -> GuppyFunctionDefinition[array[qubit, n_q], None]:
    """Produce a guppy function to apply a zixy String.

    Args:
        pauli_string (zqo.String): zixy string for the Pauli to be applied
        size (int): size of the register to apply the Pauli on

    Returns:
        GuppyFunctionDefinition that takes in a qarray[size] and applies the pauli.

    """

    @guppy.comptime
    @no_type_check
    def pauli_gate(q: array[qubit, size]) -> None:
        for idx, p in pauli_string.get_dict().items():
            if idx >= size:
                raise ValueError("Pauli index out of register index range")
            match p:
                case zqo.X:
                    x(q[idx])
                case zqo.Y:
                    y(q[idx])
                case zqo.Z:
                    z(q[idx])

    return pauli_gate


def pauli_to_cntrl_gate[n_q: nat](
    pauli_string: zqo.String, size: int, phase: float = 0.0
) -> GuppyFunctionDefinition[[qubit, array[qubit, n_q]], None]:
    r"""Produce a Guppy function for :math:`e^{i\pi\phi}P` under one control.

    The phase is applied once to the active control branch. If this operation is
    itself controlled, the phase gate must be promoted to ``cphase`` so that it
    is applied only when both controls are active.

    Args:
        pauli_string: Zixy string for the controlled Pauli to be applied.
        size: Size of the register to apply the Pauli on.
        phase: Phase applied to the active control branch, in half-turns.

    Returns:
        GuppyFunctionDefinition that takes in a control qubit and  array[size] and
        applies the pauli controlled on the control qubit.

    """

    @guppy.comptime
    @no_type_check
    def cntrl_pauli_gate(c: qubit, q: array[qubit, size]) -> None:
        for idx, p in pauli_string.get_dict().items():
            if idx >= size:
                raise ValueError("Pauli index out of register index range")
            match p:
                case zqo.X:
                    cx(c, q[idx])
                case zqo.Y:
                    cy(c, q[idx])
                case zqo.Z:
                    cz(c, q[idx])
        apply_phase(c, angle(phase))

    return cntrl_pauli_gate


def pauli_to_z_basis[n_q: nat](
    pauli_string: zqo.String, size: int
) -> Unitary[[array[qubit, n_q]], None]:
    """Produce a guppy function to change basis to/from Z-basis for a zixy String.

    Maps the given Pauli to the Z-basis on a register of given size. Pair the
    basis change with its inverse to conjugate a Pauli operation.

    Args:
        pauli_string (zqo.String): zixy string for the Pauli to change basis for
        size (int): size of the register to apply the basis change on

    Returns:
        A unitary that applies the basis change to an array of ``size`` qubits.

    """
    paulis = pauli_string.get_dict()
    if any(index >= size for index in paulis):
        raise ValueError("Pauli index out of register index range")

    @guppy.comptime(unitary=True)
    @no_type_check
    def pauli_gate(q: array[qubit, size]) -> None:
        """Apply the basis change for the supplied Pauli string."""
        for index, pauli in paulis.items():
            match pauli:
                case zqo.X:
                    h(q[index])
                case zqo.Y:
                    sdg(q[index])
                    h(q[index])

    return pauli_gate
