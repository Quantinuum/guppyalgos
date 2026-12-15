"""Toffoli decomposition using a temporary AND and one clean ancilla."""

from typing import no_type_check

from guppylang import guppy
from guppylang.std.builtins import array, control, dagger, nat
from guppylang.std.quantum import cx, discard, qubit

from guppyalgos.primitives.gate_decompositions.and_op import temp_and


@guppy.unitary
class toffoli_temp_and:
    """Toffoli with measurement-based cleanup and explicit unitary modifiers."""

    @guppy
    @no_type_check
    def __call__(control1: qubit, control2: qubit, target: qubit) -> None:
        """Apply a Toffoli using four T gates and one internally allocated ancilla.

        Compute the controls' AND into a clean ancilla, copy it onto the target
        with a CNOT, then use measurement-based uncomputation to return the
        ancilla to zero before discarding it. The target may start in any state.

        Args:
            control1: The first control qubit.
            control2: The second control qubit.
            target: The target qubit.

        """
        ancilla = qubit()
        temp_and(control1, control2, ancilla)
        cx(ancilla, target)
        with dagger:
            temp_and(control1, control2, ancilla)
        discard(ancilla)

    @guppy
    @no_type_check
    def daggered(control1: qubit, control2: qubit, target: qubit) -> None:
        """Apply the same circuit, since Toffoli is self-inverse."""
        toffoli_temp_and(control1, control2, target)

    @guppy
    @no_type_check
    def controlled[n: nat](
        control1: qubit, control2: qubit, target: qubit, controls: array[qubit, n]
    ) -> None:
        """Apply Toffoli conditioned on the additional controls."""
        _controlled_toffoli_temp_and(control1, control2, target, controls)

    @guppy
    @no_type_check
    def ctrl_daggered[n: nat](
        control1: qubit, control2: qubit, target: qubit, controls: array[qubit, n]
    ) -> None:
        """Apply the self-inverse controlled Toffoli circuit."""
        _controlled_toffoli_temp_and(control1, control2, target, controls)


@guppy
@no_type_check
def _controlled_toffoli_temp_and[n: nat](
    control1: qubit, control2: qubit, target: qubit, controls: array[qubit, n]
) -> None:
    """Control only the target action, leaving compute and cleanup unconditional."""
    ancilla = qubit()
    temp_and(control1, control2, ancilla)
    if n == 0:
        cx(ancilla, target)
    else:
        with control(controls):
            cx(ancilla, target)
    with dagger:
        temp_and(control1, control2, ancilla)
    discard(ancilla)
