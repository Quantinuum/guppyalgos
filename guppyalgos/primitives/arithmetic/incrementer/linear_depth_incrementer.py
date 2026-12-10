"""Increment a qubit register."""

from typing import no_type_check

from guppylang.decorator import guppy
from guppylang.std.builtins import array, comptime, nat
from guppylang.std.quantum import cx, discard, qubit, x

from guppyalgos.primitives.gate_decompositions.and_op import (
    temp_and_compute,
    temp_and_uncompute,
)
from guppyalgos.primitives.gate_decompositions.cnx.cnx import cnx


@guppy
@no_type_check
def _incrementer_aux[n_q: nat](
    q: array[qubit, n_q], carry: qubit, bit_idx: int, last_idx: int
) -> None:
    """Propagate the carry to the top of the register and uncompute on return."""
    if bit_idx == last_idx:
        cx(carry, q[bit_idx])
        return

    next_carry = qubit()
    temp_and_compute(carry, q[bit_idx], next_carry)
    _incrementer_aux(q, next_carry, bit_idx + 1, last_idx)
    temp_and_uncompute(carry, q[bit_idx], next_carry)
    discard(next_carry)
    cx(carry, q[bit_idx])


@guppy
@no_type_check
def _compute_active_bits(max_value: int, n_q: nat @ comptime) -> int:
    """Compute the number of active bits given a register's maximum value."""
    active_bits = 1
    threshold = 1
    while active_bits < n_q and max_value >= threshold:
        active_bits += 1
        threshold = 2 * threshold + 1
    return active_bits


@guppy
@no_type_check
def _get_max_value(n: nat @ comptime) -> int:
    result = 1
    for _ in range(n):
        result = result * 2
    return result


@guppy
@no_type_check
def _linear_depth_incrementer_1[n_q: nat](q: array[qubit, n_q]) -> None:
    _linear_depth_incrementer_2(q, _get_max_value(n_q))


@guppy
@no_type_check
def _linear_depth_incrementer_2[n_q: nat](q: array[qubit, n_q], max_value: int) -> None:
    active_bits = _compute_active_bits(max_value, n_q)

    if active_bits == 1:
        x(q[0])
        return
    if active_bits == 2:
        cx(q[0], q[1])
        x(q[0])
        return

    carry = qubit()
    temp_and_compute(q[0], q[1], carry)
    _incrementer_aux(q, carry, 2, active_bits - 1)
    temp_and_uncompute(q[0], q[1], carry)
    discard(carry)
    cx(q[0], q[1])
    x(q[0])


@guppy.unitary
class linear_depth_incrementer_1:  # noqa: D101
    @guppy
    @no_type_check
    def __call__[n_q: nat](q: array[qubit, n_q]) -> None:
        """Increment the full register."""
        _linear_depth_incrementer_1(q)

    @guppy
    @no_type_check
    def daggered[n_q: nat](q: array[qubit, n_q]) -> None:
        """Decrement the full register."""
        for i in range(n_q):
            x(q[i])
        _linear_depth_incrementer_1(q)
        for i in range(n_q):
            x(q[i])

    @guppy
    @no_type_check
    def controlled[n_q: nat, n_ctrls: nat](
        q: array[qubit, n_q], ctrls: array[qubit, n_ctrls]
    ) -> None:
        """Increment the full register when all controls are set."""
        _multi_controlled_linear_depth_incrementer(q, _get_max_value(n_q), ctrls)

    @guppy
    @no_type_check
    def ctrl_daggered[n_q: nat, n_ctrls: nat](
        q: array[qubit, n_q], ctrls: array[qubit, n_ctrls]
    ) -> None:
        """Decrement the full register when all controls are set."""
        for i in range(n_q):
            x(q[i])
        _multi_controlled_linear_depth_incrementer(q, _get_max_value(n_q), ctrls)
        for i in range(n_q):
            x(q[i])


@guppy.unitary
class linear_depth_incrementer_2:  # noqa: D101
    @guppy
    @no_type_check
    def __call__[n_q: nat](q: array[qubit, n_q], max_value: int) -> None:
        """Increment the active low bits."""
        _linear_depth_incrementer_2(q, max_value)

    @guppy
    @no_type_check
    def daggered[n_q: nat](q: array[qubit, n_q], max_value: int) -> None:
        """Decrement the active low bits."""
        active_bits = _compute_active_bits(max_value, n_q)
        for i in range(active_bits):
            x(q[i])
        _linear_depth_incrementer_2(q, max_value)
        for i in range(active_bits):
            x(q[i])

    @guppy
    @no_type_check
    def controlled[n_q: nat, n_ctrls: nat](
        q: array[qubit, n_q], max_value: int, ctrls: array[qubit, n_ctrls]
    ) -> None:
        """Increment the active low bits when all controls are set."""
        _multi_controlled_linear_depth_incrementer(q, max_value, ctrls)

    @guppy
    @no_type_check
    def ctrl_daggered[n_q: nat, n_ctrls: nat](
        q: array[qubit, n_q], max_value: int, ctrls: array[qubit, n_ctrls]
    ) -> None:
        """Decrement the active low bits when all controls are set."""
        active_bits = _compute_active_bits(max_value, n_q)
        for i in range(active_bits):
            x(q[i])
        _multi_controlled_linear_depth_incrementer(q, max_value, ctrls)
        for i in range(active_bits):
            x(q[i])


@guppy.overload(linear_depth_incrementer_1, linear_depth_incrementer_2)
def linear_depth_incrementer() -> None:
    """Support incrementer calls with or without `max_value`."""
    ...


@guppy
@no_type_check
def _cntrl_linear_depth_incrementer[n_q: nat](
    control: qubit, q: array[qubit, n_q], max_value: int
) -> None:
    active_bits = _compute_active_bits(max_value, n_q)

    if active_bits == 1:
        cx(control, q[0])
        return

    carry = qubit()
    temp_and_compute(control, q[0], carry)
    _incrementer_aux(q, carry, 1, active_bits - 1)
    temp_and_uncompute(control, q[0], carry)
    discard(carry)
    cx(control, q[0])


@guppy
@no_type_check
def _multi_controlled_linear_depth_incrementer[n_q: nat, n_ctrls: nat](
    q: array[qubit, n_q], max_value: int, ctrls: array[qubit, n_ctrls]
) -> None:
    """Reuse the single-control incrementer with the conjunction of the controls."""
    if n_ctrls == 0:
        _linear_depth_incrementer_2(q, max_value)
    elif n_ctrls == 1:
        _cntrl_linear_depth_incrementer(ctrls[0], q, max_value)
    else:
        combined = qubit()
        cnx(ctrls, combined)
        _cntrl_linear_depth_incrementer(combined, q, max_value)
        cnx(ctrls, combined)
        discard(combined)
