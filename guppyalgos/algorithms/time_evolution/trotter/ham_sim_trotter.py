"""Hamiltonian simulation using repeated Trotter steps."""

from typing import no_type_check

from guppylang import guppy
from guppylang.std.builtins import (
    Controllable,
    Daggerable,
    Function,
    Unitary,
    array,
    control,
    dagger,
    nat,
)
from guppylang.std.quantum import qubit


@guppy
@no_type_check
def _repeat_forward[n: nat](
    state: array[qubit, n],
    step: Function[[array[qubit, n], float], None],
    n_steps: int,
    time_step: float,
) -> None:
    for _ in range(n_steps):
        step(state, time_step)


@guppy(controllable=True)
@no_type_check
def _repeat_controllable[n: nat](
    state: array[qubit, n],
    step: Controllable[[array[qubit, n], float], None],
    n_steps: int,
    time_step: float,
) -> None:
    for _ in range(n_steps):
        step(state, time_step)


@guppy.unitary
class _repeat_daggerable[n: nat]:
    @guppy
    @no_type_check
    def __call__(
        state: array[qubit, n],
        step: Daggerable[[array[qubit, n], float], None],
        n_steps: int,
        time_step: float,
    ) -> None:
        for _ in range(n_steps):
            step(state, time_step)

    @guppy
    @no_type_check
    def daggered(
        state: array[qubit, n],
        step: Daggerable[[array[qubit, n], float], None],
        n_steps: int,
        time_step: float,
    ) -> None:
        for _ in range(n_steps):
            with dagger:
                step(state, time_step)


@guppy.unitary
class _repeat_unitary[n: nat]:
    @guppy
    @no_type_check
    def __call__(
        state: array[qubit, n],
        step: Unitary[[array[qubit, n], float], None],
        n_steps: int,
        time_step: float,
    ) -> None:
        for _ in range(n_steps):
            step(state, time_step)

    @guppy
    @no_type_check
    def daggered(
        state: array[qubit, n],
        step: Unitary[[array[qubit, n], float], None],
        n_steps: int,
        time_step: float,
    ) -> None:
        for _ in range(n_steps):
            with dagger:
                step(state, time_step)

    @guppy
    @no_type_check
    def controlled[m: nat](
        state: array[qubit, n],
        step: Unitary[[array[qubit, n], float], None],
        n_steps: int,
        time_step: float,
        controls: array[qubit, m],
    ) -> None:
        for _ in range(n_steps):
            with control(controls):
                step(state, time_step)

    @guppy
    @no_type_check
    def ctrl_daggered[m: nat](
        state: array[qubit, n],
        step: Unitary[[array[qubit, n], float], None],
        n_steps: int,
        time_step: float,
        controls: array[qubit, m],
    ) -> None:
        for _ in range(n_steps):
            with control(controls), dagger:
                step(state, time_step)


@guppy.overload(
    _repeat_unitary, _repeat_daggerable, _repeat_controllable, _repeat_forward
)
@no_type_check
def ham_sim_trotter[n: nat](
    state_qreg: array[qubit, n],
    trotter_step: Function[[array[qubit, n], float], None],
    n_steps: int,
    time_step: float,
) -> None:
    """Apply the supplied Trotter step repeatedly to the state register.

    The step's modifier capabilities determine which modifiers the simulation
    supports. A forward-only callback remains usable for ordinary simulation.
    Nonpositive repetition counts apply no steps.
    """
    ...
