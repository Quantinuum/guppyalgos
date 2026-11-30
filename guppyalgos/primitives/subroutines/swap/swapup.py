"""Direct SwapUp operations."""

from math import ceil, log2
from typing import no_type_check

from guppylang import guppy
from guppylang.std.builtins import (
    Function,
    array,
    comptime,
    control,
    dagger,
    nat,
)
from guppylang.std.quantum import qubit

from guppyalgos.primitives.gate_decompositions.cnx.cnu import MultiCntrlFunction
from guppyalgos.primitives.gate_decompositions.cnx.cnx import cnx
from guppyalgos.primitives.utilities.gates import _cswap


def _swapup_linear_schedule(
    n_index_qubits: int, n_state_qubits: int
) -> list[tuple[int, int, int]]:
    """Build the direct linear-scaling SwapUp controlled-swap schedule.

    Each tuple is ``(control_bit, lower, upper)``: if the little-endian index
    bit ``control_bit`` is set, the state items at ``lower`` and ``upper`` are
    swapped. The schedule moves the selected state item toward position 0 by
    applying larger strides before smaller strides.
    """
    if n_state_qubits < 2:
        raise ValueError("SwapUp requires at least two state qubits")

    expected_n_index_qubits = ceil(log2(n_state_qubits))
    if n_index_qubits != expected_n_index_qubits:
        raise ValueError(
            "SwapUp requires n_index_qubits == ceil(log2(n_state_qubits)); "
            f"got {n_index_qubits} index qubits for {n_state_qubits} state qubits"
        )

    schedule: list[tuple[int, int, int]] = []
    # Start with the most significant index bit so wide swaps happen first.
    for bit_pos in range(n_index_qubits - 1, -1, -1):
        stride = 2**bit_pos
        if bit_pos == n_index_qubits - 1:
            # Non-power-of-two registers have a shortened top swap layer.
            n_swaps = n_state_qubits - stride
        else:
            n_swaps = stride

        for lower in range(n_swaps):
            upper = lower + stride
            if upper >= n_state_qubits:
                raise ValueError(
                    "SwapUp schedule generated an out-of-range target: "
                    f"upper={upper}, n_state_qubits={n_state_qubits}"
                )
            schedule.append((bit_pos, lower, upper))

    return schedule


@guppy.comptime(unitary=True)
@no_type_check
def _swapup_linear[n_index: nat, n_items: nat, Item](
    index: array[qubit, n_index], targets: array[Item, n_items]
) -> None:
    for bit, lower, upper in comptime(_swapup_linear_schedule(n_index, n_items)):
        _cswap(index[bit], targets[lower], targets[upper])


# MultiCntrlFunction stores opaque Function callbacks, so compose cannot be daggered.
# Separate callbacks use the composer's shared control qubit for each direction.
# See https://github.com/Quantinuum/guppyalgos/issues/239.
@guppy
@no_type_check
def _swap_forward[n_index: nat, n_items: nat, Item](
    control_qubit: qubit, regs: tuple[array[qubit, n_index], array[Item, n_items]]
) -> None:
    with control(control_qubit):
        _swapup_linear(regs[0], regs[1])


@guppy
@no_type_check
def _swap_inverse[n_index: nat, n_items: nat, Item](
    control_qubit: qubit, regs: tuple[array[qubit, n_index], array[Item, n_items]]
) -> None:
    with control(control_qubit), dagger:
        _swapup_linear(regs[0], regs[1])


@guppy.comptime
@no_type_check
def _compose_swapup[k: nat, n_index: nat, n_items: nat, Item](
    operation: Function[
        [qubit, tuple[array[qubit, n_index], array[Item, n_items]]], None
    ],
    controls: array[qubit, k],
    index: array[qubit, n_index],
    targets: array[Item, n_items],
    kernel: Function[[array[qubit, k], qubit], None],
) -> None:
    # Comptime tuples retain borrowed references, avoiding runtime take/put loops.
    composer = MultiCntrlFunction(operation, kernel)
    composer.compose(controls, (index, targets))


@guppy.unitary
class swapup_linear_qubit[n_index_qubits: nat, n_state_qubits: nat]:  # noqa: D101
    @guppy(unitary=True)
    @no_type_check
    def __call__(
        index_qreg: array[qubit, n_index_qubits],
        state_qreg: array[qubit, n_state_qubits],
    ) -> None:
        """Move ``state_qreg[x]`` to ``state_qreg[0]`` with the linear SwapUp.

        ``n_state_qubits`` must be at least two. The index register must contain
        ``ceil(log2(n_state_qubits))`` qubits, with ``index_qreg[0]`` holding the least
        significant bit. Values at other state-register positions may also move.
        For non-power-of-two registers, callers must keep invalid index values at
        zero amplitude.

        Use ``with dagger`` to reverse the swap schedule and ``with control(controls)``
        to condition the operation on additional controls. These modifiers compose.
        """
        _swapup_linear(index_qreg, state_qreg)

    @guppy
    @no_type_check
    def controlled[k: nat](  # noqa: D102
        index_qreg: array[qubit, n_index_qubits],
        state_qreg: array[qubit, n_state_qubits],
        controls: array[qubit, k],
    ) -> None:
        _compose_swapup(
            _swap_forward[n_index_qubits, n_state_qubits, qubit],
            controls,
            index_qreg,
            state_qreg,
            cnx[k],
        )

    @guppy
    @no_type_check
    def ctrl_daggered[k: nat](  # noqa: D102
        index_qreg: array[qubit, n_index_qubits],
        state_qreg: array[qubit, n_state_qubits],
        controls: array[qubit, k],
    ) -> None:
        _compose_swapup(
            _swap_inverse[n_index_qubits, n_state_qubits, qubit],
            controls,
            index_qreg,
            state_qreg,
            cnx[k],
        )


@guppy.unitary
class swapup_linear_register[n_index_qubits: nat, width: nat, n_state_registers: nat]:  # noqa: D101
    @guppy(unitary=True)
    @no_type_check
    def __call__(
        index_qreg: array[qubit, n_index_qubits],
        state_qregs: array[array[qubit, width], n_state_registers],
    ) -> None:
        """Move ``state_qregs[x]`` to ``state_qregs[0]`` for little-endian ``x``.

        ``n_state_registers`` must be at least two. The index register must contain
        ``ceil(log2(n_state_registers))`` qubits, with ``index_qreg[0]`` holding
        the least significant bit. ``state_qregs`` contains ``n_state_registers``
        registers, each containing ``width`` qubits. At each scheduled step, the
        control qubit swaps ``state_qregs[lower][j]`` with ``state_qregs[upper][j]``
        for every qubit position ``j`` from ``0`` to ``width - 1``. For a
        non-power-of-two number of state registers, users must ensure no amplitude
        is present on invalid index values.

        Use ``with dagger`` to reverse the swap schedule and ``with control(controls)``
        to condition the operation on additional controls. These modifiers compose.
        """
        _swapup_linear(index_qreg, state_qregs)

    @guppy
    @no_type_check
    def controlled[k: nat](  # noqa: D102
        index_qreg: array[qubit, n_index_qubits],
        state_qregs: array[
            array[qubit, width],  # ty: ignore[not-subscriptable]
            n_state_registers,
        ],
        controls: array[qubit, k],
    ) -> None:
        _compose_swapup(
            _swap_forward[n_index_qubits, n_state_registers, array[qubit, width]],
            controls,
            index_qreg,
            state_qregs,
            cnx[k],
        )

    @guppy
    @no_type_check
    def ctrl_daggered[k: nat](  # noqa: D102
        index_qreg: array[qubit, n_index_qubits],
        state_qregs: array[
            array[qubit, width],  # ty: ignore[not-subscriptable]
            n_state_registers,
        ],
        controls: array[qubit, k],
    ) -> None:
        _compose_swapup(
            _swap_inverse[n_index_qubits, n_state_registers, array[qubit, width]],
            controls,
            index_qreg,
            state_qregs,
            cnx[k],
        )


@guppy.overload(swapup_linear_qubit, swapup_linear_register)
@no_type_check
def swapup_linear() -> None:
    """Move the qubit or register selected by an index to position zero.

    The first argument is a little-endian index register. The second is an
    array of qubits or an array of equally sized qubit registers. For index
    value ``x``, ``targets[x]`` moves to ``targets[0]``. The targets are permuted
    in place and the index is preserved; other target positions may also change.

    Use ``with dagger`` to reverse the permutation, ``with control(controls)``
    to apply it only when all controls are one, or combine both modifiers.
    Supply at least one control qubit. A single control is used directly.
    With two or more, SwapUp computes their AND into a temporary qubit,
    uses it as a shared control for all the swaps, then uncomputes it.
    The shared control is computed and used the same way with or without
    ``dagger``.
    """
    ...
