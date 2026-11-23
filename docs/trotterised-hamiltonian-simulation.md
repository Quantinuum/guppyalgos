---
file_format: mystnb
kernelspec:
  name: python3
mystnb:
  execution_mode: force
  execution_timeout: 120
---

# Trotterized Hamiltonian simulation

Trotterization approximates Hamiltonian time evolution by applying
exponentials of simpler terms:

$$
H=\sum_{j=1}^{m}h_j,
\qquad
U(t)=e^{-iHt}.
$$

## Zixy Hamiltonians

[Zixy](https://github.com/Quantinuum/zixy) stores a Hamiltonian as a sum of
coefficient-weighted Pauli strings:

$$
H=\sum_{j=1}^{m}a_jP_j,
\qquad
P_j\in\{I,X,Y,Z\}^{\otimes n}.
$$

```{code-cell} ipython3
import zixy.qubit.operator as zqo

pauli_string = zqo.String.from_str("Z0 X1", 2)
hamiltonian = zqo.RealTermSum.from_str(
    "(-0.5, Z0 X1), (-0.1, X0 Z1), (-0.2, Y0 Y1)"
)
```

- `zqo.String` represents one tensor product of Pauli operators.
- `zqo.RealTermSum` represents a Hermitian Pauli Hamiltonian by pairing those
  strings with real coefficients.
- `trotter_first_order` converts every non-identity term into a Pauli
  exponential.

## Pauli exponentials

`pauli_exp` constructs a Guppy function implementing
a Pauli-string exponential:

$$
U_P(\theta)=e^{-i\theta P/2}.
$$

```{code-cell} ipython3
from guppylang import guppy
from guppylang.std.angles import angle
from guppylang.std.builtins import array, control
from guppylang.std.quantum import qubit
from guppyalgos.primitives.pauli.pauli_exp import pauli_exp

pauli_gadget = pauli_exp(pauli_string, n_qubits=2)
@guppy
def main(flag: qubit, qs: array[qubit, 2], theta: angle) -> None:
    with control(flag):
        pauli_gadget(qs, theta)
```

The input may contain any tensor product of $I$, $X$, $Y$, and $Z$. Only its
non-identity support participates in the parity ladder:

| Pauli | Basis change before the parity ladder |
| --- | --- |
| $I$ | None; this qubit is omitted from the ladder. |
| $X$ | $H$ maps $X$ to $Z$. |
| $Y$ | Apply $S^\dagger$, then $H$, to map $Y$ to $Z$. |
| $Z$ | None; it is already in the required basis. |

For $P = Z_0X_1$, the ordinary gadget is:

```{tikz}
:alt: A Pauli gadget for Z on q_0 and X on q_1. A Hadamard changes q_1 to the Z basis, a pair of controlled-NOT gates surrounds an RZ rotation on q_1, and a final Hadamard restores the original basis.

\begin{tikzcd}[column sep=0.7cm]
\lstick{$q_0: Z$} & \qw      & \ctrl{1} & \qw                  & \ctrl{1} & \qw      & \qw \\
\lstick{$q_1: X$} & \gate{H} & \targ{}  & \gate{R_Z(\theta)} & \targ{}  & \gate{H} & \qw
\end{tikzcd}
```

The external qubit selects between identity and the Pauli exponential:

$$
C(U_P)=|0\rangle\!\langle 0|\otimes I
+|1\rangle\!\langle 1|\otimes U_P(\theta).
$$

```{tikz}
:alt: A controlled Pauli gadget for Z on q_0 and X on q_1. The external qubit controls the RZ rotation. The Hadamards and parity CNOTs are unconditional.

\begin{tikzcd}[column sep=0.7cm]
\lstick{$c$}      & \qw      & \qw      & \ctrl{2}              & \qw      & \qw      & \qw \\
\lstick{$q_0: Z$} & \qw      & \ctrl{1} & \qw                   & \ctrl{1} & \qw      & \qw \\
\lstick{$q_1: X$} & \gate{H} & \targ{}  & \gate{R_Z(\theta)}  & \targ{}  & \gate{H} & \qw
\end{tikzcd}
```

### Why only the central rotation needs a control

Each non-identity term in a Trotter step is a Pauli gadget. Its basis
changes and CX ladder form an operation $G$ that computes the parity on
one qubit. `pauli_exp` uses `ConjugationBoxParams` to express the gadget as

$$
U_P(\theta) = G^\dagger R_Z(\theta) G.
$$

With `control`, only the central $R_Z$ needs the external control. When
the control is zero, the rotation is skipped and $G^\dagger G = I$. When
it is one, the full gadget runs. In the $Z_0X_1$ example above, both
Hadamards and both CX gates stay unchanged. Even for a long Pauli string,
the entire parity ladder stays free of extra controls.

The same structure simplifies `dagger`. Each gadget keeps its basis changes
and parity ladder and inverts only the central rotation. The adjoint of
a Trotter step applies these inverse gadgets in reverse order.

An all-identity term has no parity to compute. The Trotter builders use
`global_phase(-theta / 2)` for this term, which becomes a relative phase
under control.

### Choose the circuit construction

The Pauli string fixes the operator, but it does not fix the circuit used for
the parity computation or terminal rotation. These inputs can be selected when
the gadget is built:

| Input | Default | Other supported use |
| --- | --- | --- |
| `pauli_string` | Required `zqo.String` | Any $I/X/Y/Z$ tensor product; `pauli_exp` requires at least one non-identity Pauli. |
| `n_qubits` | Required integer | May be larger than the Pauli support, provided every Pauli index is in range. |
| `cx_ladder` | `CXLadderLog` | `CXLadderLinear`, or another implementation of the `Ladder` protocol. |
| `rz_method` | `rz` | A unitary Guppy function with signature `(qubit, angle) -> None`. |

For example, this approximates $e^{-i\theta P/2}$ with a
linear CX ladder and a repeat-until-success rotation:

```{code-cell} ipython3
from guppyalgos.primitives.rotations import comparator_based_rz_cascade
from guppyalgos.primitives.subroutines.ladders import CXLadderLinear

rus_rz = comparator_based_rz_cascade(epsilon=0.1)
rus_pauli_gadget = pauli_exp(
    pauli_string,
    n_qubits=2,
    cx_ladder=CXLadderLinear,
    rz_method=rus_rz,
)
```

The comparator approximates the central $R_Z$ to the requested precision
and supports control and dagger. The basis changes and parity ladder stay
the same.

See the {doc}`Pauli-exponential notebook
<examples/pauli_exponential/pauli_exponential>` for a
complete executable example and alternative rotation implementations.

## Constructing the Trotter simulation

A first-order Trotter simulation applies the Zixy term exponentials
sequentially, then repeats the resulting step:

$$
e^{-iHt}
\approx
\left(\prod_{j=1}^{m}e^{-ih_jt/r}\right)^r,
\qquad
\text{error}=O\!\left(\frac{t^2}{r}\right).
$$

```{code-cell} ipython3
from guppylang import guppy
from guppylang.std.builtins import array
from guppylang.std.quantum import qubit
from guppyalgos.algorithms.time_evolution.trotter import ham_sim_trotter, trotter_first_order

n_state_qubits = len(hamiltonian.qubits)
trotter_step = trotter_first_order(hamiltonian, n_state_qubits)

@guppy
def simulation(state_qreg: array[qubit, n_state_qubits]) -> None:
    ham_sim_trotter(state_qreg, trotter_step, 10, 0.01)
```

The Hamiltonian and product formula determine the order and angles of the
Pauli gadgets. The same ladder and rotation choices apply to every gadget
in the sequence.

| Builder | Input Hamiltonian or schedule | Result |
| --- | --- | --- |
| `trotter_first_order` | `zqo.RealTermSum` | One forward pass through the Hamiltonian terms. |
| `trotter_higher_order` | `zqo.RealTermSum` and even `order >= 2` | Symmetric Suzuki formula; higher orders recursively reduce product-formula error. |
| `trotter_from_sequence` | Terms and `(term_index, time_factor)` pairs | Custom ordering, repeated terms, and signed time factors. |

For example, a second-order step applies half steps forward and backward,

$$
S_2(t)=
\prod_{j=1}^{m}e^{-i h_jt/2}
\prod_{j=m}^{1}e^{-i h_jt/2},
$$

and is built with:

```{code-cell} ipython3
from guppyalgos.algorithms.time_evolution.trotter import trotter_higher_order

second_order_step = trotter_higher_order(
    hamiltonian,
    n_state_qubits,
    order=2,
    cx_ladder=CXLadderLinear,
)
```

At runtime, each term receives an angle equal to its coefficient multiplied by
the sequence factor and `time_step`. Negative sequence factors implement
backward evolution.

There are two loops in this simulation. Within one step, each entry can use
a different Pauli exponential. `trotter_from_sequence` uses `@guppy.comptime`
to expand those entries into a fixed sequence of calls. In the example above,
`ham_sim_trotter` runs that same sequence ten times. A Guppy loop keeps one
copy of the step in the generated program and lets the caller choose the
repetition count at runtime.

Guppy can automatically control this loop, but it cannot automatically
dagger it. Since every iteration applies the same step, the inverse simply
repeats the adjoint step. For example, if each step applies A then B, each
inverse step applies B† then A†. The controlled dagger uses the same loop
under `with control`.

See the {doc}`Trotter Hamiltonian-simulation notebook
<examples/hamiltonian_simulation/ham_sim_trotter_demo>` for the complete
construction, execution, and
accuracy comparison.

Continue with {doc}`phase-estimation` to use controlled Trotter steps in QPE.
