"""Approximate Rz rotation with logarithmic Toffoli count."""

from math import ceil, log2
from typing import no_type_check

from guppylang import guppy
from guppylang.defs import GuppyFunctionDefinition
from guppylang.std.angles import angle
from guppylang.std.builtins import (
    Function,
    Unitary,
    array,
    comptime,
    control,
    dagger,
    exit,
    nat,
    output,
)
from guppylang.std.lang import Drop
from guppylang.std.math import tan
from guppylang.std.quantum import (
    cx,
    h,
    measure_array,
    qubit,
    s,
    sdg,
    toffoli,
    x,
    z,
)

from guppyalgos.primitives.gate_decompositions.and_op import (
    temp_and_compute,
    temp_and_uncompute,
)
from guppyalgos.utils import qarray
from guppyalgos.utils.guppy.math import floor, get_bit


@guppy.protocol
class ConstantComparator[n: nat, n_ancillas: nat]:
    """A constant comparison acting on RUS and workspace registers.

    Type parameters:
        n: Number of qubits in the input register being compared.
        n_ancillas: Number of workspace qubits required by the comparator.

    """

    @guppy.require(daggerable=True)
    @no_type_check
    def compose(
        self,
        a: array[qubit, n],
        b: array[qubit, n_ancillas],
        target: qubit,
        k: int,
    ) -> None:
        """Compare the input register against the classical constant ``k``.

        Args:
            a: The ``n``-qubit input register interpreted as an integer.
            b: The ``n_ancillas``-qubit workspace register used by the
                comparator implementation.
            target: Qubit on which to accumulate the comparison result.
            k: Classical integer against which ``a`` is compared.

        """
        ...


@guppy.struct(frozen=True)
class ConstantComparatorCascade[n: nat, n_ancillas: nat]:
    """Constant comparator configured with its AND compute and uncompute gates."""

    comp_and_op: Function[[qubit, qubit, qubit], None]
    uncomp_and_op: Function[[qubit, qubit, qubit], None]

    @guppy
    @no_type_check
    def _apply_x_gates(
        self,
        a: array[qubit, n],
        target: qubit,
        k: int,
    ) -> None:
        """Apply the comparator's constant-dependent X gates."""
        for i in range(n):
            if not get_bit(k, i):
                x(a[i])

        if not get_bit(k, comptime(n - 1)):
            x(target)

    @guppy.unitary
    class compose:  # noqa: D106 - Guppy unitary classes permit only methods.
        @guppy
        @no_type_check
        def __call__(
            self,
            a: array[qubit, n],
            b: array[qubit, n_ancillas],
            target: qubit,
            k: int,
        ) -> None:
            """Compare ``a`` against ``k``."""
            self._apply_x_gates(a, target, k)
            if get_bit(k, 0):
                self.comp_and_op(a[0], a[1], b[0])
            elif get_bit(k, 1):
                cx(a[1], b[0])
            if get_bit(k, 2) != get_bit(k, 1):
                x(b[0])
            for i in range(2, comptime(n - 1)):
                self.comp_and_op(b[i - 2], a[i], b[i - 1])
                if get_bit(k, i + 1) != get_bit(k, i):
                    x(b[i - 1])
            toffoli(b[comptime(n - 3)], a[comptime(n - 1)], target)

        @guppy
        @no_type_check
        def daggered(
            self,
            a: array[qubit, n],
            b: array[qubit, n_ancillas],
            target: qubit,
            k: int,
        ) -> None:
            """Uncompute the comparison in reverse order."""
            toffoli(b[comptime(n - 3)], a[comptime(n - 1)], target)
            for i in range(comptime(n - 2), 1, -1):
                if get_bit(k, i + 1) != get_bit(k, i):
                    x(b[i - 1])
                self.uncomp_and_op(b[i - 2], a[i], b[i - 1])
            if get_bit(k, 2) != get_bit(k, 1):
                x(b[0])
            if get_bit(k, 0):
                self.uncomp_and_op(a[0], a[1], b[0])
            elif get_bit(k, 1):
                cx(a[1], b[0])
            self._apply_x_gates(a, target, k)


@guppy.struct(frozen=True)
class ComparatorBasedRz[
    n: nat,
    n_ancillas: nat,
    ComparatorType: (
        ConstantComparator[n, n_ancillas],  # ty: ignore[invalid-type-variable-constraints]
        Drop,
    ),
]:
    r"""Apply an approximate $R_z$ rotation using comparator-based RUS.

    Implements Algorithm 1 from arXiv:2404.05618, "Single-qubit rotation
    algorithm with logarithmic Toffoli count and gate depth". The algorithm
    uses a repeat-until-success approach to approximate $R_z(\theta)$ within
    error $\varepsilon$. Its success probability is greater than $1/2$.

    Algorithm:

    1. Compute $n = 1 + \lceil \log_2(1/\varepsilon) \rceil$ and
       $k = 2^{n-1} + \lfloor 2^{n-1} \tan(\theta/2) + 1/2 \rfloor$.
    2. Prepare register $a$ in superposition $|+\rangle^{\otimes n}$.
    3. Perform the comparison $a \geq k$ on the target qubit.
    4. Apply an $S$ gate to the target qubit.
    5. Apply the inverse comparison to the target qubit.
    6. Measure register $a$: if all results are zero, succeed; otherwise apply
       $Z$ and retry.

    This struct is generic over the comparator method: any concrete type that
    implements the daggerable :class:`ConstantComparator` protocol can be used. The
    comparator owns the details of the constant comparison, while
    ``n_ancillas`` captures the workspace required by that implementation. The
    :class:`ConstantComparatorCascade` implementation is the concrete cascade
    example from the paper and realizes the comparison with Clifford+Toffoli
    operations.

    Pass the retry limit to ``compose`` so that the classical limit and the
    comparator's gate functions stay separate under ``with dagger``.

    Attributes:
        comparator: The configured constant comparator.

    """

    comparator: ComparatorType

    @guppy.unitary
    class compose:  # noqa: D106 - Guppy unitary classes permit only methods.
        @guppy
        @no_type_check
        def __call__(self, target: qubit, theta: angle, max_attempts: int) -> None:
            """Apply an approximate Rz rotation to ``target``.

            Each RUS rotation gets up to ``max_attempts`` attempts before the
            shot exits. Use ``-1`` to repeat until success.
            """
            self._apply(target, theta, max_attempts, False)

        @guppy
        @no_type_check
        def daggered(self, target: qubit, theta: angle, max_attempts: int) -> None:
            """Apply the adjoint of the rounded rotation."""
            self._apply(target, theta, max_attempts, True)

        @guppy
        @no_type_check
        def controlled[m: nat](
            self,
            target: qubit,
            theta: angle,
            max_attempts: int,
            controls: array[qubit, m],
        ) -> None:
            """Apply a controlled rotation using two RUS half-rotations."""
            self._apply_controlled(target, theta, max_attempts, controls, False)

        @guppy
        @no_type_check
        def ctrl_daggered[m: nat](
            self,
            target: qubit,
            theta: angle,
            max_attempts: int,
            controls: array[qubit, m],
        ) -> None:
            """Apply the adjoint of the controlled rotation."""
            self._apply_controlled(target, theta, max_attempts, controls, True)

    @guppy
    @no_type_check
    def _apply_controlled[m: nat](
        self,
        target: qubit,
        theta: angle,
        max_attempts: int,
        controls: array[qubit, m],
        adjoint: bool,
    ) -> None:
        # X reverses the second half-rotation on the active branch.
        half_theta = theta / 2
        self._apply(target, half_theta, max_attempts, adjoint)
        with control(controls):
            x(target)
        self._apply(target, half_theta, max_attempts, not adjoint)
        with control(controls):
            x(target)

    @guppy
    @no_type_check
    def _apply(
        self, target: qubit, theta: angle, max_attempts: int, adjoint: bool
    ) -> None:
        """Apply the rounded rotation or its adjoint."""
        half_pi = 1.57079632679489661923e0
        theta_float = float(theta)
        theta_reduced = theta_float - floor(theta_float / half_pi) * half_pi
        remainder = floor(theta_float / half_pi) % 4

        if remainder > 1:
            z(target)
        if remainder & 1 == 1:
            if adjoint:
                sdg(target)
            else:
                s(target)

        if theta_reduced == 0.0:
            return

        power = 2 ** (n - 1)
        k = power + floor(float(power) * tan(theta_reduced / 2.0) + 0.5)
        # The rounded endpoint is a quarter turn and does not fit in n bits.
        if k == 2 * power:
            if adjoint:
                sdg(target)
            else:
                s(target)
            return

        attempts = 0
        while True:
            if attempts == max_attempts:
                exit("ComparatorBasedRz reached max_attempts without success", 1)
            attempts += 1
            a_reg = qarray(n)
            b_reg = qarray(n_ancillas)

            for i in range(n):
                h(a_reg[i])

            self.comparator.compose(a_reg, b_reg, target, k)
            if adjoint:
                sdg(target)
            else:
                s(target)
            with dagger:
                self.comparator.compose(a_reg, b_reg, target, k)
            measure_array(b_reg)

            for i in range(n):
                h(a_reg[i])

            a_measurements = measure_array(a_reg)
            all_zero = True
            for i in range(n):
                if a_measurements[i].read():
                    all_zero = False
                    break

            if all_zero:
                output("attempts", attempts)
                break
            z(target)


def comparator_based_rz_cascade(
    epsilon: float,
    max_attempts: int | None = None,
) -> Unitary[[qubit, angle], None]:
    """Build a comparator-based Rz with Guppy control and dagger modifiers.

    This is a convenience function that constructs a :class:`ComparatorBasedRz`
    using the :class:`ConstantComparatorCascade` implementation. The returned
    function uses temporary AND compute and uncompute operations. Forward and
    dagger use the full error budget for one rotation. Controlled modes split
    the budget equally between two half-rotations on every control branch
    to preserve coherence during retries. The two modes can round differently
    within the requested error bound.

    Args:
        epsilon: Approximation error bound in operator norm.
        max_attempts: Maximum number of attempts per RUS rotation. When it is
            reached without a success, the shot is ended with ``exit``. If
            ``None``, the rotation repeats until success.

    Returns:
        A Guppy function with signature ``(target: qubit, theta: angle) -> None``.
        The returned function uses temporary AND compute and uncompute operations.

    Raises:
        ValueError: If ``max_attempts`` is negative.

    """
    if max_attempts is not None and max_attempts < 0:
        raise ValueError("max_attempts must be non-negative")

    attempt_limit = -1 if max_attempts is None else max_attempts
    full_rotation = _cascade_rotation(_cascade_full_rotation_width(epsilon))
    half_rotation = _cascade_rotation(_cascade_half_rotation_width(epsilon))

    @guppy.unitary
    class rz_fn:
        @guppy
        @no_type_check
        def __call__(target: qubit, theta: angle) -> None:
            rz = full_rotation()
            rz.compose(target, theta, comptime(attempt_limit))

        @guppy
        @no_type_check
        def daggered(target: qubit, theta: angle) -> None:
            rz = full_rotation()
            with dagger:
                rz.compose(target, theta, comptime(attempt_limit))

        @guppy
        @no_type_check
        def controlled[m: nat](
            target: qubit, theta: angle, controls: array[qubit, m]
        ) -> None:
            rz = half_rotation()
            with control(controls):
                rz.compose(target, theta, comptime(attempt_limit))

        @guppy
        @no_type_check
        def ctrl_daggered[m: nat](
            target: qubit, theta: angle, controls: array[qubit, m]
        ) -> None:
            rz = half_rotation()
            with control(controls), dagger:
                rz.compose(target, theta, comptime(attempt_limit))

    return rz_fn


def _cascade_rotation(n: int) -> GuppyFunctionDefinition:
    """Build a Guppy constructor for a cascade rotation with an n-bit comparator."""
    n_comparator_ancillas = n_constant_comparator_cascade_ancillas(n)

    @guppy
    @no_type_check
    def rotation() -> ComparatorBasedRz[
        comptime(n),
        comptime(n_comparator_ancillas),
        ConstantComparatorCascade[comptime(n), comptime(n_comparator_ancillas)],
    ]:
        comparator = ConstantComparatorCascade[n, n_comparator_ancillas](
            temp_and_compute, temp_and_uncompute
        )
        return ComparatorBasedRz(comparator)

    return rotation


def _cascade_full_rotation_width(epsilon: float) -> int:
    # The cascade requires at least three input bits.
    return max(3, 1 + ceil(log2(1 / epsilon)))


def _cascade_half_rotation_width(epsilon: float) -> int:
    return _cascade_full_rotation_width(epsilon / 2)


def n_constant_comparator_cascade_ancillas(n: int) -> int:
    """Return the workspace qubits required by the cascade comparator."""
    return n - 2


def n_comparator_based_rz_cascade_ancillas(epsilon: float) -> int:
    """Return the maximum ancilla count across all rotation modifiers."""
    n = _cascade_half_rotation_width(epsilon)
    return n + n_constant_comparator_cascade_ancillas(n)
