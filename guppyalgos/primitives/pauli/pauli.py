"""Pauli utils for interfacing with zixy."""

from typing import no_type_check

import zixy.qubit.operator as zqo
from guppylang import guppy
from guppylang.std.builtins import Unitary, array, nat
from guppylang.std.quantum import h, qubit, sdg, x, y, z


def pauli_to_gate[n_q: nat](
    pauli_string: zqo.String, size: int
) -> Unitary[[array[qubit, n_q]], None]:
    """Produce a Guppy function to apply a Zixy Pauli string.

    Use ``with control`` for a controlled application.

    Args:
        pauli_string (zqo.String): zixy string for the Pauli to be applied
        size (int): size of the register to apply the Pauli on

    Returns:
        A unitary that applies the Pauli string to an array of ``size`` qubits.

    """

    @guppy.comptime(unitary=True)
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
