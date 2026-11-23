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
def evolve_if_flagged(flag: qubit, qs: array[qubit, 2], theta: angle) -> None:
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

- Basis changes map every non-identity Pauli to the Z basis.
- A CX ladder computes the joint parity onto its target qubit.
- `pauli_exp` applies `R_Z` to the parity target.
- `with control` applies the external control only to the terminal rotation.
  The basis changes and parity ladder are unconditional.
- The CX ladder and basis changes are then uncomputed.
- `pauli_exp` rejects an all-identity string. For a controlled identity term,
  apply `rz(flag, -theta / 2)` to preserve its relative phase. Controlled
  Trotter builders handle this case directly.

### Choose the circuit construction

The Pauli string fixes the operator, but it does not fix the circuit used for
the parity computation or terminal rotation. These inputs can be selected when
the gadget is built:

| Input | Default | Other supported use |
| --- | --- | --- |
| `pauli_string` | Required `zqo.String` | Any $I/X/Y/Z$ tensor product; `pauli_exp` requires at least one non-identity Pauli. |
| `n_qubits` | Required integer | May be larger than the Pauli support, provided every Pauli index is in range. |
| `cx_ladder` | `CXLadderLog` | `CXLadderLinear`, or another implementation of the `Ladder` protocol. |
| `rz_method` | `rz` | A compatible unitary Guppy function with signature `(qubit, angle) -> None`. |

For example, this uses a linear CX ladder and a unitary RZ implementation made
from two half-angle rotations:

```{code-cell} ipython3
from guppylang.std.quantum import rz
from guppyalgos.primitives.subroutines.ladders import CXLadderLinear

@guppy(unitary=True)
def split_rz(q: qubit, theta: angle) -> None:
    rz(q, theta / 2)
    rz(q, theta / 2)

custom_gadget = pauli_exp(
    pauli_string, n_qubits=2, cx_ladder=CXLadderLinear, rz_method=split_rz
)
```

For measurement-based rotations, use the forward-only
{doc}`depth-one Pauli phasor <examples/pauli_exponential/pauli_phasor_depth1>`.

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

The Hamiltonian and product-formula order determine the sequence of Pauli
exponentials. The ladder and rotation inputs are passed to every term, so one
choice changes the complete Trotter step consistently.

| Builder | Input Hamiltonian or schedule | Result |
| --- | --- | --- |
| `trotter_first_order` | `zqo.RealTermSum` | One forward pass through the non-identity terms. |
| `cntrl_trotter_first_order` | `zqo.RealTermSum` | Controlled forward pass; retains identity terms as relative phases. |
| `trotter_higher_order` | `zqo.RealTermSum` and even `order >= 2` | Symmetric Suzuki formula; higher orders recursively reduce product-formula error. |
| `cntrl_trotter_higher_order` | Same inputs plus controlled rotation methods | Controlled symmetric Suzuki formula. |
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
backward evolution. `ham_sim_trotter` then repeats the completed step
`n_steps` times.

See the {doc}`Trotter Hamiltonian-simulation notebook
<examples/hamiltonian_simulation/ham_sim_trotter_demo>` for the complete
construction, execution, and
accuracy comparison.

Continue with {doc}`phase-estimation` to use controlled Trotter steps in QPE.
