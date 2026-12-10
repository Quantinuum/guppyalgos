# Symbolic tests

`test_symbolic.py` contains tests for checking classical reversible circuits of guppyalgos on every input of each tested size, with the verifier in `guppyalgos.testing.symbolic` that `docs/testing.md` explains. The file `test_verifier.py` contains tests for the verifier itself.

## Adding a test

Add a row to `CASES` in `test_symbolic.py`: `(component, shapes, spec, sizes, zero, ancillas, modifiers)`.

- `component`: the guppy function to test, with at most 4 arguments. For more, write a test that calls `verify` directly, like `test_cnx_ladder_logdepth`.
- `shapes`: one entry per argument. `"q"` is a qubit, `"n"` an array of `n` qubits, and `"i"` an index register for `n` items. For other types, give a tuple of Guppy types with `{n}` for the size, such as `("n", "array[qubit, comptime({n} + 1)]", "array[qubit, 4]")` for arrays of `n`, `n + 1` and 4 qubits. For a size that Python computes, an entry can also be a function of `n` that returns the type, such as `lambda n: f"array[qubit, {n.bit_length()}]"` for an array of `n.bit_length()` qubits.
- `spec`: a Python function in `guppyalgos/testing/symbolic/specs.py`, or in `test_symbolic.py` if it depends on test data, that takes the value of each argument before the circuit, and returns their values after it, as a tuple. A qubit array comes as a `SymInt`, an integer that can be added, subtracted, compared and sliced (least significant bit first), and a qubit as a `SymBit`. For example, an adder that adds `a` into `b` modulo 2^n uses `add`, and its controlled version uses `with_control(add)`.
- `sizes`: the values of `n` to check. For example, most tests use the constant `SIZES`, or `SMALL_SIZES` when the test is slow. Leave out the sizes the function doesn't support, as `SIZES[1:]` does for n = 1.
- `zero`: the arguments that start in |0> instead of holding any input, such as a clean carry. They are named `a`, `b`, `c` and `d` by position.
- `ancillas`: the most qubits the function may hold at once besides its arguments, as a number or a function of `n`. Use `None` to skip this check.
- `modifiers`: an optional `Modifiers` instance; if omitted, no modifiers are tested. Select flags explicitly with `Modifiers(UnitaryFlags.Control)`, `UnitaryFlags.Dagger`, `UnitaryFlags.Unitary`, or `UnitaryFlags.NoFlags`. The default is one control; use `Modifiers(UnitaryFlags.Unitary, n_controls=k)` to test control modes with 1 to `k` controls. Modifier tests use the smallest, middle and largest sizes and without the ancilla count.

A function with these argument shapes and no return value goes directly into a row. Other functions need a wrapper in `test_symbolic.py`, for example for:

- classical arguments, such as the constant `k` in `multiplier_in_place_by(k)`;
- a method of a struct, such as `method(ToffoliLadderLinear, "descending")`;
- two functions checked together, such as an adder then its dagger in `adder_then_dagger`;
- a circuit that a library factory builds from classical data, such as `hamming_weight`.
