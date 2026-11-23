"""Pauli Exponential Gadget Implementation."""

from __future__ import annotations

from typing import no_type_check

import zixy.qubit.operator as zqo
from guppylang import comptime, guppy
from guppylang.std.angles import angle
from guppylang.std.builtins import Unitary, array, nat
from guppylang.std.quantum import qubit, rz

from guppyalgos.primitives.pauli import pauli_to_z_basis
from guppyalgos.primitives.subroutines.conjugation import ConjugationBoxParams
from guppyalgos.primitives.subroutines.ladders import (
    CXLadderLinear,
    CXLadderLog,
    Ladder,
)

# The built-in ladders implement the Guppy protocol structurally.
type _CXLadder = type[Ladder] | type[CXLadderLinear] | type[CXLadderLog]


def pauli_exp[n_state_q: nat](
    pauli_string: zqo.String,
    n_qubits: int,
    cx_ladder: _CXLadder = CXLadderLog,
    rz_method: Unitary[[qubit, angle], None] = rz,
) -> Unitary[[array[qubit, n_state_q], angle], None]:
    r"""Generate a guppy function to apply the exponential of a Pauli string.

    The Pauli exponential is implemented using the standard decomposition into basis
    changes, CX ladder and RZ rotation. The CX ladder method and RZ decomposition
    method are provided as inputs to allow for flexibility in the implementation.
    The Linear depth CXLadder ladder uses a staircase cascade of CX gates, while the
    Logarithmic depth CXLadder ladder uses a higher CX overhead to achieve
    logarithmic depth.

    $$
    e^{-i \frac{\theta}{2} P} = B^{\dagger} \cdot CX_{ladder}^{\dagger}
    \cdot R_Z(\theta) \cdot CX_{ladder} \cdot B
    $$

    The gadget supports control and dagger and requires a unitary RZ callback.
    The conjugation box combines the basis change and CX ladder in its
    uncontrolled preparation ``G``. External controls apply only to the terminal
    rotation.

    Where $P$ is the Pauli string to be exponentiated, $B$ is the basis change
    to the Z basis, $CX_{ladder}$ is the CX ladder entangling the qubits acted on
    by the Pauli string, and $R_Z(\theta)$ is the RZ rotation on the target qubit
    of the ladder.

    .. code-block:: python3

        from guppyalgos.primitives.pauli.pauli_exp import pauli_exp
        from guppylang.std.quantum import rz, qubit
        from guppyalgos.primitives.subroutines.ladders import CXLadderLinear
        import zixy.qubit.operator as zqo
        n_state_qubits = 4
        pauli_string = zqo.String.from_str("Z0 X1 Y2 Z3", n_state_qubits)
        cx_ladder_method = CXLadderLinear
        rz_method = rz
        pauli_gadget = pauli_exp(
            pauli_string, n_state_qubits, cx_ladder_method, rz_method
        )


    Args:
        pauli_string (zqo.String): zixy String representing the Pauli to be
            exponentiated
        n_qubits: number of qubits in the register to apply the Pauli exponential on
        cx_ladder (Ladder): CXLadder method to use for the CX ladder
        rz_method: Unitary RZ implementation.

    """
    if pauli_string.is_identity():
        raise ValueError(
            "Pauli exponential requires at least 1 non-identity Pauli operators"
        )

    change_basis = pauli_to_z_basis(pauli_string, n_qubits)
    support = sorted(pauli_string.get_dict())
    parity_qubit = support[-1]

    @guppy.comptime(daggerable=True)
    @no_type_check
    def compute_parity(qs: array[qubit, n_qubits]) -> None:
        change_basis(qs)
        if len(support) > 1:
            # Borrow the supported qubits as an array in ladder order.
            cx_ladder().ascending([qs[index] for index in support])

    @guppy(unitary=True)
    @no_type_check
    def rotate(qs: array[qubit, comptime(n_qubits)], theta: angle) -> None:
        rz_method(qs[comptime(parity_qubit)], theta)

    @guppy(unitary=True)
    @no_type_check
    def pauli_gadget_fn(qs: array[qubit, comptime(n_qubits)], theta: angle) -> None:
        box = ConjugationBoxParams(compute_parity, rotate)
        box.compose(qs, theta)

    return pauli_gadget_fn
