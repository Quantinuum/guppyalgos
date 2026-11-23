"""Hamiltonian simulation using repeated Trotter steps."""

from __future__ import annotations

from typing import no_type_check

from guppylang import guppy
from guppylang.std.builtins import Function, Unitary, array, control, dagger, nat
from guppylang.std.quantum import qubit


@guppy.unitary
class _simulate:
    @guppy(controllable=True)
    @no_type_check
    def __call__[n: nat](
        state_qreg: array[qubit, n],
        step: Unitary[[array[qubit, n], float], None],
        n_steps: int,
        time_step: float,
    ) -> None:
        for _ in range(n_steps):
            step(state_qreg, time_step)

    @guppy
    @no_type_check
    def daggered[n: nat](
        state_qreg: array[qubit, n],
        step: Unitary[[array[qubit, n], float], None],
        n_steps: int,
        time_step: float,
    ) -> None:
        for _ in range(n_steps):
            with dagger:
                step(state_qreg, time_step)

    @guppy
    @no_type_check
    def ctrl_daggered[n: nat, m: nat](
        state_qreg: array[qubit, n],
        step: Unitary[[array[qubit, n], float], None],
        n_steps: int,
        time_step: float,
        controls: array[qubit, m],
    ) -> None:
        for _ in range(n_steps):
            with control(controls), dagger:
                step(state_qreg, time_step)


@guppy
@no_type_check
def _forward[n: nat](
    state_qreg: array[qubit, n],
    step: Function[[array[qubit, n], float], None],
    n_steps: int,
    time_step: float,
) -> None:
    for _ in range(n_steps):
        step(state_qreg, time_step)


@guppy.overload(_simulate, _forward)
def ham_sim_trotter() -> None:
    """Repeat a Trotter step on the state register.

    Call ``ham_sim_trotter(state_qreg, step, n_steps, time_step)`` with a
    Guppy function that takes the register and the time per step. Nonpositive
    counts leave the register untouched. A unitary step also supports
    ``with control``, ``with dagger``, and their combination.

    A step built by :func:`trotter_from_sequence` expands its different Pauli
    exponentials at compile time. The outer Guppy loop calls the same step
    each time, so the repetition count can vary at runtime. Unrolling this
    loop at compile time would emit a separate call for every repetition.

    Guppy can derive control for a runtime loop but cannot derive its dagger.
    The inverse repeats the adjoint of the supplied step, and the controlled
    inverse controls each adjoint step.
    """
