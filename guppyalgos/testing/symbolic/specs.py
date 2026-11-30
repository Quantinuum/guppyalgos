"""Python specifications of the circuits that the symbolic tests check."""

from __future__ import annotations

from collections.abc import Callable
from functools import partial, reduce
from operator import and_, xor
from typing import Any

from guppyalgos.testing.symbolic.symint import SymBit, SymInt


def if_else[T: (SymBit, SymInt, list)](c: SymBit, u: T, v: T) -> T:
    """Symbolic ``u if c else v`` for bits, registers, and lists of them.

    Lists are selected pairwise, recursively preserving their structure.
    """
    if isinstance(u, list):
        return [if_else(c, x, y) for x, y in zip(u, v, strict=True)]
    return u.mux(c, v) if isinstance(u, SymInt) else (c & u) | (~c & v)  # ty: ignore[unsupported-operator]


def with_control(spec: Callable[..., tuple]) -> Callable[..., tuple]:
    """Return a spec that applies ``spec`` only when all its controls are set."""

    def controlled(c: SymBit | SymInt, *regs: Any, **kwargs: Any) -> tuple:
        on = reduce(and_, c) if isinstance(c, SymInt) else c
        return c, *map(partial(if_else, on), spec(*regs, **kwargs), regs)

    return controlled


def majority(a: SymBit, b: SymBit, c: SymBit) -> SymBit:
    """Return the boolean function that holds when at least two input bits are set."""
    return (a & b) | (a & c) | (b & c)


def half_add(a: SymBit, b: SymBit, c: SymBit) -> tuple[SymBit, SymBit, SymBit]:
    """Add the bit ``a`` into ``b``, with the carry in ``c``."""
    return a, a ^ b, c ^ (a & b)


def half_add_inverse(a: SymBit, s: SymBit, c: SymBit) -> tuple[SymBit, SymBit, SymBit]:
    """Undo ``half_add``, where ``s`` holds the sum."""
    b = a ^ s
    return a, b, c ^ (a & b)


def full_add(
    c: SymBit, a: SymBit, b: SymBit, d: SymBit
) -> tuple[SymBit, SymBit, SymBit, SymBit]:
    """Add the bits ``c`` and ``a`` into ``b``, with the carry in ``d``."""
    return c, a, c ^ a ^ b, d ^ majority(c, a, b)


def full_add_inverse(
    c: SymBit, a: SymBit, s: SymBit, d: SymBit
) -> tuple[SymBit, SymBit, SymBit, SymBit]:
    """Undo ``full_add``, where ``s`` holds the sum."""
    b = c ^ a ^ s
    return c, a, b, d ^ majority(c, a, b)


def add(a: SymInt, b: SymInt) -> tuple[SymInt, SymInt]:
    """Add ``a`` into ``b``."""
    return a, (a + b)[: len(a)]


def add_carry(a: SymInt, b: SymInt, c: SymBit) -> tuple[SymInt, SymInt, SymBit]:
    """Add ``a`` into ``b``, writing the overflow into initially zero ``c``."""
    return a, (a + b)[: len(a)], (a + b)[len(a)]


def sub(a: SymInt, b: SymInt) -> tuple[SymInt, SymInt]:
    """Subtract ``a`` from ``b``."""
    return a, (b - a)[: len(a)]


def sub_carry(a: SymInt, b: SymInt, c: SymBit) -> tuple[SymInt, SymInt, SymBit]:
    """Subtract ``a`` from ``b``, writing the borrow into initially zero ``c``."""
    return a, (b - a)[: len(a)], (b - a)[len(a)]


def same[T](*regs: T) -> tuple[T, ...]:
    """Return every argument unchanged."""
    return regs


def add_product(a: SymInt, b: SymInt, p: SymInt) -> tuple[SymInt, SymInt, SymInt]:
    """Add the product of ``a`` and ``b`` into ``p``."""
    return a, b, (p + a.mul_mod(b))[: len(a)]


def mul_const(a: SymInt, k: int) -> tuple[SymInt]:
    """Multiply ``a`` by the constant ``k``."""
    return (a.mul_mod(k),)


def multiply_by_power(e: SymInt, a: SymInt, base: int) -> tuple[SymInt, SymInt]:
    """Multiply ``a`` by the constant ``base`` to the power ``e``."""
    if not a.bits:
        return e, a
    for bit in e:
        a = a.mul_mod(base).mux(bit, a)
        base = base**2 % 2 ** len(a)
    return e, a


def xor_hamming_weight(m: SymInt, w: SymInt) -> tuple[SymInt, SymInt]:
    """XOR into ``w`` the number of qubits of ``m`` that are set."""
    count = reduce(SymInt.__add__, (SymInt([bit]) for bit in m))
    return m, SymInt(map(xor, w, count))


def less(a: SymInt, b: SymInt, t: SymBit) -> tuple[SymInt, SymInt, SymBit]:
    """Flip ``t`` if ``a < b``."""
    return a, b, t ^ (a < b)


def inc(q: SymInt) -> tuple[SymInt]:
    """Add 1 to ``q``."""
    return ((q + 1)[: len(q)],)


def dec(q: SymInt) -> tuple[SymInt]:
    """Subtract 1 from ``q``."""
    return ((q - 1)[: len(q)],)


def on_low_bits(spec: Callable[..., tuple]) -> Callable[..., tuple]:
    """Restrict ``spec`` to the bits needed for bound ``n`` on an n-qubit register."""

    def restricted(*regs: Any) -> tuple:
        *rest, q = regs
        k = (len(q) + 1).bit_length()
        *out, low = spec(*rest, q[:k])
        return *out, SymInt([*low, *q[k:]])

    return restricted


def multi_controlled_x(c: SymInt, t: SymBit) -> tuple[SymInt, SymBit]:
    """Flip ``t`` if every qubit of ``c`` is set."""
    return c, t ^ reduce(and_, c)


def multi_controlled_x_dirty(
    c: SymInt, t: SymBit, x: SymBit, y: SymBit
) -> tuple[SymInt, SymBit, SymBit, SymBit]:
    """Flip ``t`` if every qubit of ``c`` is set, leaving the borrowed qubits as is."""
    return c, t ^ reduce(and_, c), x, y


def equal(lhs: SymInt, rhs: SymInt, flag: SymBit) -> tuple[SymInt, SymInt, SymBit]:
    """Flip ``flag`` if ``lhs`` and ``rhs`` are equal."""
    return lhs, rhs, flag ^ (lhs == rhs)


def fanout(c: SymBit, q: SymInt) -> tuple[SymBit, SymInt]:
    """Flip every qubit of ``q`` if ``c`` is set."""
    return c, SymInt(x ^ c for x in q)


def toffoli_v_chain(a: SymInt, b: SymInt, t: SymBit) -> tuple[SymInt, SymInt, SymBit]:
    """Flip ``t`` by the last link of a chain of Toffolis running up ``a``."""
    link = a[0]
    for i in range(1, len(a)):
        link = a[i] ^ (link & b[i - 1])
    return a, b, t ^ (link & b[-1])


def cswap[T: (SymBit, SymInt)](c: SymBit, a: T, b: T) -> tuple[T, T]:
    """Swap the bits or registers ``a`` and ``b`` if ``c`` is set."""
    return if_else(c, b, a), if_else(c, a, b)


def swap_if_both[T: (SymBit, SymInt)](
    c: SymBit, d: SymBit, a: T, b: T
) -> tuple[SymBit, SymBit, T, T]:
    """Swap the qubits or registers ``a`` and ``b`` if ``c`` and ``d`` are set."""
    return c, d, *cswap(c & d, a, b)


def swap_up(index: SymInt, state: list[SymInt]) -> tuple[SymInt, list[SymInt]]:
    """Select each reversible swap layer using list-aware if_else."""
    s = list(state)
    for bit in reversed(range(len(index))):
        stride = 2**bit
        swapped = list(s)
        for lower in range(min(stride, len(s) - stride)):
            upper = lower + stride
            swapped[lower], swapped[upper] = s[upper], s[lower]
        s = if_else(index[bit], swapped, s)
    for i, x in enumerate(state):  # what the swaps must do for an index in range
        s[0] = if_else(index == i, x, s[0])
    return index, s


def decode(index: SymInt, out: SymInt) -> tuple[SymInt, SymInt]:
    """Flip ``out[i]`` if ``index`` holds ``i``."""
    return index, SymInt(x ^ (index == i) for i, x in enumerate(out))


def flip_prefix(index: SymInt, state: SymInt) -> tuple[SymInt, SymInt]:
    """Flip ``state[k]`` for every ``k`` below ``index``, and nothing out of range."""
    return index, SymInt(
        s ^ (~(index < k + 1) & (index < len(state))) for k, s in enumerate(state)
    )


def cx_ladder(
    q: SymInt, descending: bool = False, dagger: bool = False
) -> tuple[SymInt]:
    """Apply a CX from each qubit of ``q`` to the next one."""
    bits = q.bits[::-1] if descending else list(q.bits)
    steps = range(len(bits) - 1)
    for i in reversed(steps) if dagger else steps:
        bits[i + 1] ^= bits[i]
    return (SymInt(bits[::-1] if descending else bits),)


def toffoli_ladder(
    q: SymInt, descending: bool = False, dagger: bool = False
) -> tuple[SymInt]:
    """Apply a Toffoli from each pair of qubits of ``q`` to the qubit after it."""
    bits = q.bits[::-1] if descending else list(q.bits)
    steps = range(0, len(bits) - 2, 2)
    for i in reversed(steps) if dagger else steps:
        bits[i + 2] ^= bits[i] & bits[i + 1]
    return (SymInt(bits[::-1] if descending else bits),)


def cnx_ladder(
    a: SymInt,
    b: list[SymInt],
    t: SymBit,
    x: SymInt,
    y: SymInt,
    ancillae: SymInt,
    inverse: bool = False,
) -> tuple[SymInt, list[SymInt], SymBit, SymInt, SymInt, SymInt]:
    """Apply the C^nX ladder ending at ``t``, reversed when ``inverse`` is set."""
    wires = [*a, t]
    steps = range(len(a))
    for i in reversed(steps) if inverse else steps:
        wires[i + 1] ^= reduce(and_, b[i], wires[i])
    return SymInt(wires[:-1]), b, wires[-1], x, y, ancillae
