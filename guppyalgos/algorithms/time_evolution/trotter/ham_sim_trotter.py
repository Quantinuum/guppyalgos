"""Hamiltonian Simulation using Trotterization."""

from typing import no_type_check

from guppylang import guppy
from guppylang.std.builtins import Function, array, nat
from guppylang.std.quantum import qubit


@guppy
@no_type_check
def ham_sim_trotter[n_state_q: nat](
    state_qreg: array[qubit, n_state_q],
    trotter_step: Function[[array[qubit, n_state_q], float], None],
    n_steps: int,
    time_step: float,
) -> None:
    """Apply a full Hamiltonian simulation using Trotter steps.

    Preserves the order of terms in the provided Trotter step sequence.

    Args:
        state_qreg: The quantum state register to evolve.
        trotter_step: A Guppy function implementing a single Trotter step.
        n_steps: The number of Trotter steps to apply.
        time_step: The time step for each Trotter step.

    Returns:
        None.

    """
    for _ in range(n_steps):
        trotter_step(state_qreg, time_step)
