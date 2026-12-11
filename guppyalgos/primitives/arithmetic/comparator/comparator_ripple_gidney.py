"""Ripple-carry Gidney quantum comparator using temporary logical ANDs.

This module implements an unsigned little-endian quantum comparator that computes
``a < b`` by propagating the carry chain of ``~a + b`` using Gidney's temporary
logical AND and measurement-based uncomputation [1, 2].

References:
    [1] Gidney, C. (2018). Halving the cost of quantum addition. Quantum, 2, 74.
    https://arxiv.org/abs/1709.06648
    [2] Babbush, R., et al. (2018). Encoding electronic spectra in quantum circuits
    with linear T complexity. Phys. Rev. X, 8, 041015.
    https://arxiv.org/abs/1805.03662

"""

from typing import no_type_check

from guppylang import guppy
from guppylang.std.builtins import array, comptime, dagger, nat
from guppylang.std.quantum import cx, discard_array, qubit, x

from guppyalgos.primitives.arithmetic.adder.adder_ripple_gidney import (
    _g_majority_gate,
)
from guppyalgos.primitives.gate_decompositions.and_op import temp_and
from guppyalgos.primitives.utilities.gates import transversal
from guppyalgos.utils import qarray


def _check_positive_width(n: int) -> None:
    """Validate that the register width is at least one qubit."""
    if n < 1:
        msg = f"The comparator needs at least one bit, got {n}"
        raise ValueError(msg)


@guppy
@no_type_check
def _toggle_target_controlled[n_controls: nat](
    msb_carry: qubit,
    target: qubit,
    controls: array[qubit, n_controls],
) -> None:
    """XOR ``msb_carry`` into ``target``, conditioned on ``controls``."""
    if n_controls == 0:
        cx(msb_carry, target)
        return

    work = qarray(n_controls)
    temp_and(controls[0], msb_carry, work[0])
    for k in range(1, n_controls):
        temp_and(controls[k], work[k - 1], work[k])

    cx(work[n_controls - 1], target)

    for k in range(n_controls - 1, 0, -1):
        with dagger:
            temp_and(controls[k], work[k - 1], work[k])
    with dagger:
        temp_and(controls[0], msb_carry, work[0])
    discard_array(work)


@guppy
@no_type_check
def _controlled_comparator_ripple_gidney[n: nat, n_controls: nat](
    a_reg: array[qubit, n],
    b_reg: array[qubit, n],
    target: qubit,
    controls: array[qubit, n_controls],
) -> None:
    """Compare little-endian ``a_reg`` and ``b_reg`` under external controls."""
    comptime(_check_positive_width(n))
    transversal(x, a_reg)

    anc = qarray(n)
    temp_and(a_reg[0], b_reg[0], anc[0])

    for i in range(n - 1):
        _g_majority_gate(a_reg[i + 1], b_reg[i + 1], anc[i], anc[i + 1])

    _toggle_target_controlled(anc[n - 1], target, controls)

    for i in range(n - 1):
        with dagger:
            _g_majority_gate(
                a_reg[n - 1 - i],
                b_reg[n - 1 - i],
                anc[n - 2 - i],
                anc[n - 1 - i],
            )

    with dagger:
        temp_and(a_reg[0], b_reg[0], anc[0])
    discard_array(anc)
    transversal(x, a_reg)


@guppy
@no_type_check
def _comparator_ripple_gidney_kernel[n: nat](
    a_reg: array[qubit, n],
    b_reg: array[qubit, n],
    target: qubit,
) -> None:
    """Run the shared comparator kernel with zero external controls."""
    no_controls = qarray(0)
    _controlled_comparator_ripple_gidney(a_reg, b_reg, target, no_controls)
    discard_array(no_controls)


@guppy.unitary
class comparator_ripple_gidney[n: nat]:  # noqa: D101 -- Guppy requires docstring on __call__.
    @guppy
    @no_type_check
    def __call__(
        a_reg: array[qubit, n],
        b_reg: array[qubit, n],
        target: qubit,
    ) -> None:
        """Compare two unsigned little-endian registers via Gidney MBU carry ripple.

        Implements ``|a⟩|b⟩|z⟩ -> |a⟩|b⟩|z XOR [a < b]⟩`` while leaving both
        input registers unchanged. Computes the carry-out of ``~a + b`` using
        temporary logical ANDs and measurement-based uncomputation [1, 2],
        costing ``4n`` T gates and ``n`` internal clean ancilla qubits (or
        ``4(n + k)`` T gates and ``n + k`` clean ancillas with ``k`` external
        controls).

        References:
            [1] Gidney, C. (2018). Halving the cost of quantum addition.
            Quantum, 2, 74. https://arxiv.org/abs/1709.06648
            [2] Babbush, R., et al. (2018). Encoding electronic spectra in
            quantum circuits with linear T complexity. Phys. Rev. X, 8, 041015.
            https://arxiv.org/abs/1805.03662

        Args:
            a_reg: Little-endian register containing ``a`` (preserved).
            b_reg: Little-endian register containing ``b`` (preserved).
            target: Target qubit flipped iff ``a < b``.

        """
        _comparator_ripple_gidney_kernel(a_reg, b_reg, target)

    @guppy
    @no_type_check
    def daggered(
        a_reg: array[qubit, n],
        b_reg: array[qubit, n],
        target: qubit,
    ) -> None:
        """Apply the adjoint of the self-inverse Gidney comparator."""
        _comparator_ripple_gidney_kernel(a_reg, b_reg, target)

    @guppy
    @no_type_check
    def controlled[n_controls: nat](
        a_reg: array[qubit, n],
        b_reg: array[qubit, n],
        target: qubit,
        controls: array[qubit, n_controls],
    ) -> None:
        """Flip ``target`` iff ``a < b`` and every qubit in ``controls`` is 1."""
        _controlled_comparator_ripple_gidney(a_reg, b_reg, target, controls)

    @guppy
    @no_type_check
    def ctrl_daggered[n_controls: nat](
        a_reg: array[qubit, n],
        b_reg: array[qubit, n],
        target: qubit,
        controls: array[qubit, n_controls],
    ) -> None:
        """Apply the adjoint of the controlled Gidney comparator."""
        _controlled_comparator_ripple_gidney(a_reg, b_reg, target, controls)
