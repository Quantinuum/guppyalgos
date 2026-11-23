"""Hamiltonian simulation using repeated Trotter steps."""

from __future__ import annotations

from typing import no_type_check

from guppylang import guppy
from guppylang.std.builtins import Unitary, array, control, dagger, nat
from guppylang.std.quantum import qubit


@guppy.unitary
class ham_sim_trotter:
    """Simulate Hamiltonian evolution by repeating a unitary Trotter step."""

    @guppy(controllable=True)
    @no_type_check
    def __call__[n: nat](
        state_qreg: array[qubit, n],
        step_function: Unitary[[array[qubit, n], float], None],
        repeats: int,
        time_step: float,
    ) -> None:
        """Repeat a Trotter step on the state register.

        Args:
            state_qreg: State register to evolve.
            step_function: Unitary that evolves the register for one time step.
            repeats: Step count. Nonpositive counts leave the state unchanged.
            time_step: Evolution time per step.

        """
        for _ in range(repeats):
            step_function(state_qreg, time_step)

    @guppy
    @no_type_check
    def daggered[n: nat](
        state_qreg: array[qubit, n],
        step_function: Unitary[[array[qubit, n], float], None],
        repeats: int,
        time_step: float,
    ) -> None:
        """Repeat the adjoint step."""
        for _ in range(repeats):
            with dagger:
                step_function(state_qreg, time_step)

    @guppy
    @no_type_check
    def ctrl_daggered[n: nat, m: nat](
        state_qreg: array[qubit, n],
        step_function: Unitary[[array[qubit, n], float], None],
        repeats: int,
        time_step: float,
        controls: array[qubit, m],
    ) -> None:
        """Repeat the controlled adjoint step."""
        for _ in range(repeats):
            with control(controls), dagger:
                step_function(state_qreg, time_step)
