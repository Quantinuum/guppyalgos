"""Shared helpers for constructing Trotter product formulas."""

from __future__ import annotations

from typing import no_type_check

import zixy.qubit.operator as zqo
from guppylang import guppy
from guppylang.std.angles import angle
from guppylang.std.builtins import Unitary, array, nat
from guppylang.std.global_phase import global_phase
from guppylang.std.quantum import qubit, rz

from guppyalgos.primitives.pauli.pauli_exp import pauli_exp
from guppyalgos.primitives.subroutines.ladders import CXLadderLog, Ladder


def trotter_from_sequence[n_state_q: nat](
    ham_terms: list[zqo.RealTerm],
    sequence: list[tuple[int, float]],
    n_state_qubits: int,
    cx_ladder: type[Ladder] = CXLadderLog,
    rz_method: Unitary[[qubit, angle], None] = rz,
) -> Unitary[[array[qubit, n_state_q], float], None]:
    """Build a Trotter step from Pauli-term indices and time factors.

    The sequence is evaluated from left to right. Each ``(term_index,
    time_factor)`` entry selects a term :math:`c_j P_j` from ``ham_terms`` and
    applies its Pauli exponential or identity phase with the runtime angle
    ``c_j * time_factor * time_step``. Repeated indices repeat a term's
    exponential, while negative factors implement a signed backward evolution.

    The schedule is expanded at compile time so Guppy can apply modifiers to
    each term. Only ``time_step`` is supplied when the generated function runs.

    Args:
        ham_terms: Ordered Pauli terms available to the sequence.
        sequence: Ordered ``(term_index, time_factor)`` execution schedule.
        n_state_qubits: Number of qubits in the state register.
        cx_ladder: CX ladder implementation used by each Pauli exponential.
        rz_method: Unitary implementation of the Pauli-exponential RZ rotations.

    Returns:
        A unitary Guppy function that applies the weighted sequence.

    Raises:
        IndexError: If a sequence index is outside ``ham_terms``.

    """
    schedule = []
    # Suzuki sequences repeat terms, so build each Pauli exponential only once.
    exponentials = {}
    for index, factor in sequence:
        if not 0 <= index < len(ham_terms):
            raise IndexError("Trotter sequence term index out of range")
        term = ham_terms[index]
        if index not in exponentials:
            exponentials[index] = (
                None
                if term.string.is_identity()
                else pauli_exp(term.string, n_state_qubits, cx_ladder, rz_method)
            )
        schedule.append((exponentials[index], term.coeff * factor))

    @guppy.comptime(unitary=True)
    @no_type_check
    def trotter_step(
        state_qreg: array[qubit, n_state_qubits], time_step: float
    ) -> None:
        for exponential, coefficient in schedule:
            theta = angle(time_step * coefficient)
            if exponential is None:
                global_phase(-theta / 2)
            else:
                exponential(state_qreg, theta)

    return trotter_step
