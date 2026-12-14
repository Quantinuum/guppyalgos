"""Toffoli decomposition using a temporary AND and one clean ancilla."""

from typing import no_type_check

from guppylang import guppy
from guppylang.std.builtins import dagger
from guppylang.std.quantum import cx, discard, qubit

from guppyalgos.primitives.gate_decompositions.and_op import temp_and


@guppy
@no_type_check
def toffoli_temp_and(control1: qubit, control2: qubit, target: qubit) -> None:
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
