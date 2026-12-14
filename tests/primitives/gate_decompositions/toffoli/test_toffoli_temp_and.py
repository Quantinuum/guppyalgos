"""Tests for the temporary-AND Toffoli decomposition."""

from typing import no_type_check

from guppylang import guppy
from guppylang.std.builtins import output
from guppylang.std.quantum import (
    collect_measurements,
    cx,
    h,
    measure_array,
    toffoli,
)

from guppyalgos.primitives.gate_decompositions.toffoli import toffoli_temp_and
from guppyalgos.testing.symbolic import verify
from guppyalgos.utils import qarray


def test_toffoli_temp_and_symbolic() -> None:
    """Check every basis input, ancilla cleanup, and the one-ancilla bound."""
    verify(
        toffoli_temp_and,
        lambda a, b, target: (a, b, target ^ (a & b)),
        ancillas=1,
    )


def test_toffoli_temp_and_coherent() -> None:
    """Compare with native Toffoli on entangled inputs, including target phases."""

    @guppy
    @no_type_check
    def main() -> None:
        inputs = qarray(3)
        references = qarray(3)
        for i in range(3):
            h(inputs[i])
            cx(inputs[i], references[i])

        toffoli_temp_and(inputs[0], inputs[1], inputs[2])
        toffoli(inputs[0], inputs[1], inputs[2])

        for i in range(3):
            cx(inputs[i], references[i])
            h(inputs[i])
        output("inputs", collect_measurements(measure_array(inputs)))
        output("references", collect_measurements(measure_array(references)))

    shots = main.emulator(7).with_seed(42).with_shots(32).run()
    for shot in shots.collated_shots():
        assert shot["inputs"][0] == [False] * 3
        assert shot["references"][0] == [False] * 3
