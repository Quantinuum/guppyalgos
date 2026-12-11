"""Phase estimation."""

from typing import no_type_check

from guppylang.decorator import guppy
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

from guppyalgos.primitives.subroutines.qft import qft


@guppy
@no_type_check
def _qpe_forward[n_q_a: nat, UnitaryRegs](
    phase_reg: array[qubit, n_q_a],
    unitary_regs: UnitaryRegs,
    power_oracle: Function[[qubit, UnitaryRegs, int], None],
) -> None:
    for n_index in range(n_q_a):
        power_oracle(phase_reg[n_index], unitary_regs, 2**n_index)
    with dagger:
        qft(phase_reg)


@guppy.unitary
class _qpe_daggerable[n_q_a: nat, UnitaryRegs]:
    @guppy
    @no_type_check
    def __call__(
        phase_reg: array[qubit, n_q_a],
        unitary_regs: UnitaryRegs,
        power_oracle: Daggerable[[qubit, UnitaryRegs, int], None],
    ) -> None:
        for i in range(n_q_a):
            power_oracle(phase_reg[i], unitary_regs, 2**i)
        with dagger:
            qft(phase_reg)

    @guppy
    @no_type_check
    def daggered(
        phase_reg: array[qubit, n_q_a],
        unitary_regs: UnitaryRegs,
        power_oracle: Daggerable[[qubit, UnitaryRegs, int], None],
    ) -> None:
        qft(phase_reg)
        for i in range(n_q_a):
            index = n_q_a - 1 - i
            power = 2**index
            with dagger:
                power_oracle(phase_reg[index], unitary_regs, power)


@guppy.unitary
class _qpe_controllable[n_q_a: nat, UnitaryRegs]:
    @guppy
    @no_type_check
    def __call__(
        phase_reg: array[qubit, n_q_a],
        unitary_regs: UnitaryRegs,
        power_oracle: Controllable[[qubit, UnitaryRegs, int], None],
    ) -> None:
        for i in range(n_q_a):
            power_oracle(phase_reg[i], unitary_regs, 2**i)
        with dagger:
            qft(phase_reg)

    @guppy
    @no_type_check
    def controlled[n_controls: nat](
        phase_reg: array[qubit, n_q_a],
        unitary_regs: UnitaryRegs,
        power_oracle: Controllable[[qubit, UnitaryRegs, int], None],
        controls: array[qubit, n_controls],
    ) -> None:
        for i in range(n_q_a):
            power = 2**i
            with control(controls):
                power_oracle(phase_reg[i], unitary_regs, power)
        with control(controls), dagger:
            qft(phase_reg)


@guppy.unitary
class _qpe_unitary[n_q_a: nat, UnitaryRegs]:
    @guppy
    @no_type_check
    def __call__(
        phase_reg: array[qubit, n_q_a],
        unitary_regs: UnitaryRegs,
        power_oracle: Unitary[[qubit, UnitaryRegs, int], None],
    ) -> None:
        for i in range(n_q_a):
            power_oracle(phase_reg[i], unitary_regs, 2**i)
        with dagger:
            qft(phase_reg)

    @guppy
    @no_type_check
    def daggered(
        phase_reg: array[qubit, n_q_a],
        unitary_regs: UnitaryRegs,
        power_oracle: Unitary[[qubit, UnitaryRegs, int], None],
    ) -> None:
        qft(phase_reg)
        for i in range(n_q_a):
            index = n_q_a - 1 - i
            power = 2**index
            with dagger:
                power_oracle(phase_reg[index], unitary_regs, power)

    @guppy
    @no_type_check
    def controlled[n_controls: nat](
        phase_reg: array[qubit, n_q_a],
        unitary_regs: UnitaryRegs,
        power_oracle: Unitary[[qubit, UnitaryRegs, int], None],
        controls: array[qubit, n_controls],
    ) -> None:
        for i in range(n_q_a):
            power = 2**i
            with control(controls):
                power_oracle(phase_reg[i], unitary_regs, power)
        with control(controls), dagger:
            qft(phase_reg)

    @guppy
    @no_type_check
    def ctrl_daggered[n_controls: nat](
        phase_reg: array[qubit, n_q_a],
        unitary_regs: UnitaryRegs,
        power_oracle: Unitary[[qubit, UnitaryRegs, int], None],
        controls: array[qubit, n_controls],
    ) -> None:
        with control(controls):
            qft(phase_reg)
        for i in range(n_q_a):
            index = n_q_a - 1 - i
            power = 2**index
            with control(controls), dagger:
                power_oracle(phase_reg[index], unitary_regs, power)


@guppy.overload(_qpe_unitary, _qpe_daggerable, _qpe_controllable, _qpe_forward)
@no_type_check
def qpe[n_q_a: nat, UnitaryRegs](
    phase_reg: array[qubit, n_q_a],
    unitary_regs: UnitaryRegs,
    power_oracle: Function[[qubit, UnitaryRegs, int], None],
) -> None:
    """Algorithmic primitive for canonical quantum phase estimation.

    QPE inherits the control and dagger capabilities of its power oracle. A
    plain function can still be used for forward QPE.

    Args:
        phase_reg: The phase register on which the phase is written.
        unitary_regs: Registers acted on by the powered controlled unitary.
            It is the responsibility of the powered unitary to interpret this
            set of registers correctly.
        power_oracle: Controlled oracle that applies the requested unitary power.

    Returns:
        The binary power phase kickback encoded ancilla register
        in superposition with the unitary registers.

    """
    ...
