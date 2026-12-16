"""Shared helpers for single- and multi-register fanout operations."""

from typing import no_type_check

from guppylang import guppy
from guppylang.defs import GuppyFunctionDefinition
from guppylang.std.builtins import array, nat
from guppylang.std.quantum import qubit
from guppylang_internals.tys.ty import UnitaryFlags


def fanout_from_data[TargetRegs, n_data: nat](
    data: list[bool] | list[list[bool]],
    fan_out_flat_fn: GuppyFunctionDefinition[[qubit, array[qubit, n_data]], None],
) -> GuppyFunctionDefinition[[qubit, TargetRegs], None]:
    """Build a single- or multi-register fanout from a flat Guppy operation.

    The ``True`` entries in ``data`` identify selected data qubits. For nested
    data, selected qubits from every target register are gathered into one
    flat array before ``fan_out_flat_fn`` is called. The operation is invoked
    once across all registers in row-major order. An all-false mask is a no-op.

    The generated function supports the same control and dagger modifiers as
    the flat operation. Measurement-based callbacks can still be used forward.

    This is useful for measurement-based fanout, where the flat operation can be
    implemented with a single measurement and feed-forward correction, rather than
    one measurement per target register, leading to constant depth.

    Args:
        data: Boolean mask for one target register or equally sized masks for
            a rectangular register array.
        fan_out_flat_fn: In-place Guppy operation that borrows the control and
            flat data-qubit register.

    Returns:
        A Guppy function accepting a control and target register shape
        matching ``data``.

    Raises:
        TypeError: If ``data`` is not a non-empty boolean list or nested list.
        ValueError: If nested target masks have unequal lengths.

    """
    # Borrow the selected qubits at compile time so Guppy can apply modifiers
    # directly to the flat operation without modifying the register bookkeeping.
    flags = getattr(fan_out_flat_fn.wrapped, "unitary_flags", UnitaryFlags.NoFlags)
    decorate = guppy.comptime(
        controllable=UnitaryFlags.Control in flags,
        daggerable=UnitaryFlags.Dagger in flags,
    )

    match data:
        case [bool(), *_] if all(isinstance(bit, bool) for bit in data):
            n_state_qubits = len(data)
            data_bits = [bit for bit, selected in enumerate(data) if selected]

            @decorate
            @no_type_check
            def fan_out_single_target_fn(
                control: qubit,
                qreg: array[qubit, n_state_qubits],
            ) -> None:
                if data_bits:
                    fan_out_flat_fn(control, [qreg[i] for i in data_bits])

            return fan_out_single_target_fn

        case [[bool(), *_], *_] if all(
            isinstance(bits, list) and all(isinstance(bit, bool) for bit in bits)
            for bits in data
        ):
            nested_data = data
            if len({len(bits) for bits in nested_data}) != 1:
                raise ValueError(
                    "For fanout on multiple output registers, "
                    "the bitstrings must all be the same length"
                )

            n_target_registers = len(nested_data)
            n_state_qubits = len(nested_data[0])
            positions = [
                (row, col)
                for row, bits in enumerate(nested_data)
                for col, selected in enumerate(bits)
                if selected
            ]

            @decorate
            @no_type_check
            def fan_out_multi_target_fn(
                control: qubit,
                target_qregs: array[
                    array[qubit, n_state_qubits],
                    n_target_registers,
                ],
            ) -> None:
                if positions:
                    fan_out_flat_fn(
                        control, [target_qregs[row][col] for row, col in positions]
                    )

            return fan_out_multi_target_fn

        case _:
            raise TypeError(
                "Invalid data argument for fanout; expected list[bool] "
                "or list[list[bool]]"
            )
