"""Shared helpers for LCU and qubitization tests."""

from __future__ import annotations

from dataclasses import dataclass
from math import ceil, log2
from typing import no_type_check

import numpy as np
import zixy.qubit.pauli as zqp
from guppylang import guppy
from guppylang.defs import GuppyFunctionDefinition
from guppylang.std.builtins import array, comptime, control, nat
from guppylang.std.quantum import qubit, toffoli, x
from numpy.typing import NDArray

from guppyalgos.algorithms.select import (
    build_cntrl_select_unary_from_data,
    build_select_unary_from_data,
    select_pauli_term,
)


@dataclass(frozen=True)
class LCUData:
    """Classical Hamiltonian data used to build LCU oracles."""

    n_state_qubits: int
    n_terms: int
    n_prep_qubits: int
    pauli_strings: list[zqp.String]
    coeffs: list[float | complex]
    coefficient_phases: list[float]
    l1_norm: float

    @property
    def amplitudes(self) -> NDArray[np.float64]:
        """Return normalized PREPARE amplitudes for the Hamiltonian terms."""
        return np.sqrt(np.abs(self.coeffs) / self.l1_norm)

    @classmethod
    def from_hamiltonian(
        cls,
        ham_op: zqp.RealTermSum | zqp.ComplexTermSum,
    ) -> LCUData:
        """Build classical data for LCU oracles."""
        terms = list(ham_op.to_terms())
        coeffs = [term.coeff for term in terms]

        return cls(
            n_state_qubits=len(ham_op.qubits),
            n_terms=len(terms),
            n_prep_qubits=ceil(log2(len(terms))),
            pauli_strings=[
                term.string  # ty: ignore[unresolved-attribute]
                for term in terms
            ],
            coeffs=coeffs,
            coefficient_phases=[float(np.angle(coeff) / np.pi) for coeff in coeffs],
            l1_norm=sum(abs(coeff) for coeff in coeffs),
        )


def _build_small_select[n_prep_q: nat, n_state_q: nat](
    data: LCUData,
) -> GuppyFunctionDefinition[[array[qubit, n_prep_q], array[qubit, n_state_q]], None]:
    """Select a phased Pauli using one or two address qubits."""
    n_state_qubits = data.n_state_qubits
    n_prep_qubits = data.n_prep_qubits
    terms = [
        select_pauli_term(pauli_string, n_state_qubits, phase)
        for pauli_string, phase in zip(
            data.pauli_strings, data.coefficient_phases, strict=True
        )
    ]

    first, second = terms[:2]
    if n_prep_qubits == 1:

        @guppy
        @no_type_check
        def select_single(
            prep: array[qubit, 1], state: array[qubit, n_state_qubits]
        ) -> None:
            x(prep[0])
            first(prep[0], state)
            x(prep[0])
            second(prep[0], state)

        return select_single

    third, fourth = terms[2], terms[-1]
    has_fourth = len(terms) == 4

    @guppy
    @no_type_check
    def select_pair(prep: array[qubit, 2], state: array[qubit, n_state_qubits]) -> None:
        x(prep[0])
        x(prep[1])
        with control(prep[0]):
            first(prep[1], state)
        x(prep[0])
        with control(prep[0]):
            second(prep[1], state)
        x(prep[0])
        x(prep[1])
        with control(prep[0]):
            third(prep[1], state)
        x(prep[0])
        if comptime(has_fourth):
            with control(prep[0]):
                fourth(prep[1], state)

    return select_pair


def build_single_cntrl_select[n_state_q: nat](
    data: LCUData,
) -> GuppyFunctionDefinition[[array[qubit, 1], array[qubit, n_state_q]], None]:
    """Build a single-control SELECT oracle from LCU data."""
    if data.n_terms != 2:
        raise ValueError(f"Expected a two-term Hamiltonian, got {data.n_terms} terms")
    assert data.n_prep_qubits == 1

    return _build_small_select(data)


def build_cntrl_single_cntrl_select[n_state_q: nat](
    data: LCUData,
) -> GuppyFunctionDefinition[[qubit, array[qubit, 1], array[qubit, n_state_q]], None]:
    """Build an externally controlled two-term SELECT oracle from LCU data."""
    if data.n_terms != 2:
        raise ValueError(f"Expected a two-term Hamiltonian, got {data.n_terms} terms")
    assert data.n_prep_qubits == 1
    n_state_qubits = data.n_state_qubits

    first, second = [
        select_pauli_term(pauli_string, n_state_qubits, phase)
        for pauli_string, phase in zip(
            data.pauli_strings,
            data.coefficient_phases,
            strict=True,
        )
    ]

    @guppy
    @no_type_check
    def cntrl_select(
        flag: qubit,
        prep: array[qubit, 1],
        state: array[qubit, n_state_qubits],
    ) -> None:
        x(prep[0])
        with control(flag):
            first(prep[0], state)
        x(prep[0])
        with control(flag):
            second(prep[0], state)

    return cntrl_select


def build_double_cntrl_select[n_state_q: nat](
    data: LCUData,
) -> GuppyFunctionDefinition[[array[qubit, 2], array[qubit, n_state_q]], None]:
    """Build a doubly-controlled SELECT oracle from LCU data."""
    if not (3 <= data.n_terms <= 4):
        raise ValueError(
            f"Expected a three or four-term Hamiltonian, got {data.n_terms} terms"
        )
    assert data.n_prep_qubits == 2

    return _build_small_select(data)


def build_unary_iteration_select[n_prep_q: nat, n_state_q: nat](
    data: LCUData,
    comp_and_op: GuppyFunctionDefinition[[qubit, qubit, qubit], None] = toffoli,
    uncomp_and_op: GuppyFunctionDefinition[[qubit, qubit, qubit], None] = toffoli,
) -> GuppyFunctionDefinition[[array[qubit, n_prep_q], array[qubit, n_state_q]], None]:
    """Build a unary-iteration SELECT oracle from LCU data.

    Args:
        data: Classical Hamiltonian data used to build SELECT.
        comp_and_op: Function to compute temporary AND operations.
        uncomp_and_op: Function to uncompute temporary AND operations.

    Returns:
        The unary-iteration SELECT function.

    """
    n_state_qubits = data.n_state_qubits
    n_prep_qubits = data.n_prep_qubits

    if data.n_prep_qubits == 1:
        return _build_small_select(data)

    select_unary = build_select_unary_from_data(
        list(zip(data.pauli_strings, data.coefficient_phases, strict=True)),
        lambda item: select_pauli_term(item[0], n_state_qubits, item[1]),
        comp_and_op=comp_and_op,
        uncomp_and_op=uncomp_and_op,
    )

    @guppy
    @no_type_check
    def select(
        prep: array[qubit, n_prep_qubits],
        state: array[qubit, n_state_qubits],
    ) -> None:
        select_unary(prep, state)

    return select


def build_cntrl_unary_iteration_select[n_prep_q: nat, n_state_q: nat](
    data: LCUData,
    comp_and_op: GuppyFunctionDefinition[[qubit, qubit, qubit], None] = toffoli,
    uncomp_and_op: GuppyFunctionDefinition[[qubit, qubit, qubit], None] = toffoli,
) -> GuppyFunctionDefinition[
    [qubit, array[qubit, n_prep_q], array[qubit, n_state_q]], None
]:
    """Build an externally controlled unary-iteration SELECT from LCU data.

    Args:
        data: Classical Hamiltonian data used to build SELECT.
        comp_and_op: Function to compute temporary AND operations.
        uncomp_and_op: Function to uncompute temporary AND operations.

    Returns:
        The externally controlled unary-iteration SELECT function.

    """
    n_state_qubits = data.n_state_qubits
    n_prep_qubits = data.n_prep_qubits

    if n_prep_qubits == 1:
        return build_cntrl_single_cntrl_select(data)

    controlled_select_unary = build_cntrl_select_unary_from_data(
        list(zip(data.pauli_strings, data.coefficient_phases, strict=True)),
        lambda item: select_pauli_term(item[0], n_state_qubits, item[1]),
        comp_and_op=comp_and_op,
        uncomp_and_op=uncomp_and_op,
    )

    @guppy
    @no_type_check
    def cntrl_select(
        control: qubit,
        prep: array[qubit, n_prep_qubits],
        state: array[qubit, n_state_qubits],
    ) -> None:
        controlled_select_unary(control, prep, state)

    return cntrl_select
