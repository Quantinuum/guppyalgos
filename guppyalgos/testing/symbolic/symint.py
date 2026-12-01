"""Bits and integers that are boolean functions, to write specifications with."""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from typing import TYPE_CHECKING, Literal, NoReturn, overload

if TYPE_CHECKING:
    from dd.autoref import Function


class SymBit:
    """A qubit in a specification: a boolean function of the input bits."""

    def __init__(self, f: Function) -> None:
        """Wrap the BDD ``f``."""
        self.f = f

    def _apply(
        self, op: Literal["and", "or", "xor", "equiv"], other: SymBit | bool
    ) -> SymBit:
        """Combine with a bit or a bool by the ``dd`` operator ``op``."""
        if isinstance(other, bool):
            other_f = self.f.bdd.true if other else self.f.bdd.false
        elif isinstance(other, SymBit):
            other_f = other.f
        else:
            raise TypeError(f"expected a SymBit or a bool, not {type(other).__name__}")
        return SymBit(self.f.bdd.apply(op, self.f, other_f))

    def __and__(self, other: SymBit | bool) -> SymBit:
        """Return the AND."""
        return self._apply("and", other)

    def __or__(self, other: SymBit | bool) -> SymBit:
        """Return the OR."""
        return self._apply("or", other)

    def __xor__(self, other: SymBit | bool) -> SymBit:
        """Return the XOR."""
        return self._apply("xor", other)

    __rand__, __ror__, __rxor__ = __and__, __or__, __xor__

    def __invert__(self) -> SymBit:
        """Return the NOT."""
        return SymBit(~self.f)

    def __eq__(self, other: SymBit | bool) -> SymBit:  # ty: ignore[invalid-method-override]
        """Return the bit that holds where both bits are equal."""
        return self._apply("equiv", other)

    def __ne__(self, other: SymBit | bool) -> SymBit:  # ty: ignore[invalid-method-override]
        """Return the bit that holds where the bits differ."""
        return self._apply("xor", other)

    def __bool__(self) -> NoReturn:
        """Refuse to be a bool, which would pick one branch for every input."""
        raise TypeError("a SymBit has no truth value: use &, |, ~ or specs.if_else")


class SymInt:
    """An unsigned integer whose bits are boolean functions."""

    def __init__(self, bits: Iterable[SymBit]) -> None:
        """Store the bits, least significant first."""
        self.bits = list(bits)

    def __iter__(self) -> Iterator[SymBit]:
        """Iterate over the bits."""
        return iter(self.bits)

    def __len__(self) -> int:
        """Return the number of bits."""
        return len(self.bits)

    def __bool__(self) -> NoReturn:
        """Refuse to be a bool, which would pick one branch for every input."""
        raise TypeError("a SymInt has no truth value: compare it or use specs.if_else")

    @overload
    def __getitem__(self, i: int) -> SymBit: ...

    @overload
    def __getitem__(self, i: slice) -> SymInt: ...

    def __getitem__(self, i: int | slice) -> SymBit | SymInt:
        """Return bit ``i``, or the bits of a slice as a new integer."""
        return SymInt(self.bits[i]) if isinstance(i, slice) else self.bits[i]

    def _pair(self, other: SymInt | int) -> tuple[list[SymBit], list[SymBit]]:
        """Return both operands as bit lists of the same width."""
        bdd = self.bits[0].f.bdd
        if isinstance(other, int):
            if other < 0:
                raise ValueError("a SymInt is unsigned")
            width = max(len(self), other.bit_length())
            other = SymInt(
                SymBit(bdd.true if other >> k & 1 else bdd.false) for k in range(width)
            )
        n = max(len(self), len(other))
        pad = [SymBit(bdd.false)] * n
        return (self.bits + pad)[:n], (other.bits + pad)[:n]

    def __add__(self, other: SymInt | int) -> SymInt:
        """Add, keeping the carry."""
        a, b = self._pair(other)
        carry, out = SymBit(a[0].f.bdd.false), []
        for x, y in zip(a, b, strict=True):
            out.append(x ^ y ^ carry)
            carry = (x & y) | (carry & (x ^ y))
        return SymInt([*out, carry])

    def __sub__(self, other: SymInt | int) -> SymInt:
        """Subtract, keeping the borrow."""
        a, b = self._pair(other)
        total = SymInt(a) + SymInt(~y for y in b) + 1
        return SymInt([*total.bits[: len(a)], ~total.bits[len(a)]])

    def mul_mod(self, other: SymInt | int) -> SymInt:
        """Multiply modulo 2 to the number of bits of ``self``."""
        a, b = self._pair(other)
        n, zero = len(self), SymBit(a[0].f.bdd.false)
        acc = SymInt([zero] * n)
        for k, y in enumerate(b[:n]):
            acc = (acc + SymInt([zero] * k + [x & y for x in a[: n - k]]))[:n]
        return acc

    def __lt__(self, other: SymInt | int) -> SymBit:
        """Return the boolean function that holds where ``self < other``."""
        return (self - other).bits[-1]

    def __eq__(self, other: SymInt | int) -> SymBit:  # ty: ignore[invalid-method-override]
        """Return the boolean function that holds where ``self == other``."""
        a, b = self._pair(other)
        equal = SymBit(a[0].f.bdd.true)
        for x, y in zip(a, b, strict=True):
            equal &= x == y
        return equal

    def __ne__(self, other: SymInt | int) -> SymBit:  # ty: ignore[invalid-method-override]
        """Return the boolean function that holds where ``self != other``."""
        return ~(self == other)

    def mux(self, cond: SymBit, other: SymInt | int) -> SymInt:
        """Select ``self`` if ``cond`` holds and ``other`` otherwise."""
        a, b = self._pair(other)
        return SymInt((cond & x) | (~cond & y) for x, y in zip(a, b, strict=True))
