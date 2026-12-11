"""A symbolic interpreter for the HUGR of classical reversible circuits in guppy."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from functools import reduce
from operator import add, and_, mul, neg, or_, sub
from operator import xor as bit_xor
from typing import TYPE_CHECKING, Any

import networkx as nx
from guppylang.defs import GuppyFunctionDefinition
from hugr import Hugr, Node, ops, val
from hugr.std.collections.static_array import StaticArrayVal

from guppyalgos.primitives.gate_decompositions.and_op import temp_and
from guppyalgos.primitives.gate_decompositions.cnx.ccu import ccz
from guppyalgos.primitives.gate_decompositions.cnx.cnx import _rtof4

if TYPE_CHECKING:
    from dd.autoref import BDD, Function

# what a wire holds: a BDD or an XBasis for a qubit, an int, a (tag, fields) sum,
# a list, a function node or None
Value = Any

PreparedRegion = tuple[
    list[tuple[Node, Any, str, list[tuple[int, int]]]], dict[int, list[Value]]
]


def xor(u: Function, v: Function) -> Function:
    """Return the XOR of two boolean functions, for which ``dd`` has no operator."""
    return u.bdd.apply("xor", u, v)


def and_compute(sim: Sim, a: Function, b: Function, t: Function) -> list[Function]:
    """Run the AND gadget as a Toffoli onto a target that must be |0>."""
    if t != t.bdd.false:
        raise AssertionError("the AND gadget needs its target in |0>")
    return [a, b, a & b]


def rtof4_compute(
    sim: Sim, a: Function, b: Function, c: Function, t: Function
) -> list[Function]:
    """Run a relative-phase CCCX of controls a, b and c onto a target in |0>."""
    if t != t.bdd.false:
        raise AssertionError("the relative-phase CCCX needs its target in |0>")
    sim.pending.append((a & b, c))
    return [a, b, c, a & b & c]


def rtof4_uncompute(
    sim: Sim, a: Function, b: Function, c: Function, t: Function
) -> list[Function]:
    """Undo a relative-phase CCCX of controls a, b and c, which removes its phase."""
    if t != a & b & c or (a & b, c) not in sim.pending:
        raise AssertionError(
            "the relative-phase CCCX is undone on other controls or a wrong target"
        )
    sim.pending.remove((a & b, c))
    return [a, b, c, t.bdd.false]


class XBasis:
    """A qubit after an H gate, which holds H|v> for a boolean function ``v``."""

    def __init__(self, v: Function) -> None:
        """Keep the boolean function ``v`` that the qubit held before the h."""
        self.v = v


def refuse_h(qubits: Iterable[Value], receiver: str) -> None:
    """Raise an error if a qubit is in the X basis, which ``receiver`` can't take."""
    if any(isinstance(q, XBasis) for q in qubits):
        raise NotImplementedError(
            f"{receiver} gets a qubit that an H gate left in the X basis"
        )


def discard(q: Function | XBasis) -> None:
    """Discard a qubit, which must be back in |0>."""
    if isinstance(q, XBasis) or q != q.bdd.false:
        raise AssertionError("a qubit is discarded while not in |0>")


def boolean(b: bool) -> tuple[int, list[Value]]:
    """Return a HUGR boolean."""
    return (int(b), [])


def put(arr: list[Value], i: int, x: Value) -> list[Value]:
    """Return a copy of ``arr`` with ``x`` at index ``i``."""
    return [*arr[:i], x, *arr[i + 1 :]]


def swap(arr: list[Value], i: int, j: int) -> list[Value]:
    """Exchange two occupied slots in a copy of the array."""
    for index in (i, j):
        assert 0 <= index < len(arr), "an array index is out of range"
        assert arr[index] is not None, "an array slot is empty"
    result = list(arr)
    result[i], result[j] = result[j], result[i]
    return [(1, [result])]


def flat(args: Iterable[Value]) -> list[Value]:
    """Return the qubits in ``args``, a list of qubits and qubit arrays, in order."""
    return [q for arg in args for q in (flat(arg) if isinstance(arg, list) else [arg])]


def merge(m: Function, one: Any, zero: Any) -> Any:
    """Combine the results of the two branches of an ``if`` on the outcome ``m``."""
    same_type = type(one) is type(zero)
    if same_type and isinstance(one, type(m)):  # qubits, outcomes and the sign
        return m.bdd.ite(m, one, zero)
    if same_type and isinstance(one, list | tuple) and len(one) == len(zero):
        return type(one)(merge(m, a, b) for a, b in zip(one, zero, strict=True))
    if not same_type or one != zero:
        raise NotImplementedError("a measurement outcome changes a classical value")
    return one


def hugr_name(definition: GuppyFunctionDefinition) -> str:
    """Return the name that a guppy function has in the HUGR it compiles to."""
    f = definition.wrapped.python_func  # ty: ignore[unresolved-attribute]
    return f"{f.__module__}.{f.__qualname__}"


COUNT = {  # how each op changes the number of qubits allocated and not freed
    "tket.quantum.QAlloc": 1,
    "tket.quantum.QFree": -1,
    "tket.quantum.MeasureFree": -1,
}

LOGIC: dict[str, Callable[..., Function]] = {
    "logic.Not": lambda u: ~u,
    "logic.And": and_,
    "logic.Or": or_,
    "logic.Xor": xor,
    "logic.Eq": lambda u, v: ~xor(u, v),
}

WRAPPING_INT_OPS: dict[str, Callable[..., int]] = {
    "arithmetic.int.iadd": add,
    "arithmetic.int.isub": sub,
    "arithmetic.int.imul": mul,
    "arithmetic.int.ineg": neg,
    "arithmetic.int.ior": or_,
    "arithmetic.int.ixor": bit_xor,
}

INT_ARITHMETIC = {*WRAPPING_INT_OPS, "arithmetic.int.ishr", "arithmetic.int.idivmod_u"}

OPS: dict[str, Callable[..., list[Value] | None]] = {
    "tket.quantum.H": lambda q: [q.v if isinstance(q, XBasis) else XBasis(q)],
    "tket.quantum.QFree": discard,
    "tket.measurement.Read": lambda b: [b],
    "tket.guppy.drop": lambda x: None,
    "arithmetic.int.idiv_s": lambda a, b: [a // b],
    "arithmetic.int.imod_s": lambda a, b: [a % b],
    "arithmetic.int.ipow": lambda a, b: [a**b],
    "arithmetic.int.ieq": lambda a, b: [boolean(a == b)],
    "arithmetic.int.ine": lambda a, b: [boolean(a != b)],
    "arithmetic.int.ilt_s": lambda a, b: [boolean(a < b)],
    "arithmetic.int.ile_s": lambda a, b: [boolean(a <= b)],
    "arithmetic.int.igt_s": lambda a, b: [boolean(a > b)],
    "arithmetic.int.ige_s": lambda a, b: [boolean(a >= b)],
    "arithmetic.int.iu_to_s": lambda a: [a],
    "arithmetic.conversions.itousize": lambda a: [a % 2**64],
    "collections.borrow_arr.new_array": lambda *xs: [list(xs)],
    "collections.borrow_arr.discard_all_borrowed": lambda arr: None,
    "collections.borrow_arr.borrow": lambda arr, i: [put(arr, i, None), arr[i]],
    "collections.borrow_arr.return": lambda arr, i, x: [put(arr, i, x)],
    "collections.borrow_arr.is_borrowed": lambda arr, i: [arr, boolean(arr[i] is None)],
    "collections.borrow_arr.get": lambda arr, i: [(1, [arr[i]]), arr],
    "collections.borrow_arr.set": lambda arr, i, x: [(1, [arr[i], put(arr, i, x)])],
    "collections.borrow_arr.swap": swap,
    "collections.borrow_arr.unpack": lambda arr: arr,
    "collections.borrow_arr.clone": lambda arr: [arr, list(arr)],
    "collections.borrow_arr.to_array": lambda arr: [arr],
    "collections.borrow_arr.from_array": lambda arr: [arr],
    "collections.array.new_array": lambda *xs: [list(xs)],
    "collections.array.unpack": lambda arr: arr,
    "collections.static_array.get": lambda arr, i: [(1, [arr[i]])],
}


def signed(value: int, width: int) -> int:
    """Interpret the low bits as a signed HUGR integer."""
    sign_bit = 1 << (width - 1)
    return (value + sign_bit) % (2 * sign_bit) - sign_bit


def int_arithmetic(name: str, log_width: int, args: list[Value]) -> list[Value]:
    """Run fixed-width HUGR arithmetic on concrete integers."""
    width = 1 << log_width
    if name in WRAPPING_INT_OPS:
        return [signed(WRAPPING_INT_OPS[name](*args), width)]
    # Logical shifts and unsigned division treat the inputs as bit patterns.
    a, b = (value % (1 << width) for value in args)
    if name == "arithmetic.int.ishr":
        return [signed(a >> b, width)]
    return [signed(result, width) for result in divmod(a, b)]


def const(v: val.Value) -> Value:
    """Decode a HUGR constant."""
    if isinstance(v, val.Sum):
        return (v.tag, [const(x) for x in v.vals])
    if isinstance(v, StaticArrayVal):
        return [const(x) for x in v.v]
    if isinstance(v, val.Extension) and v.name == "StaticArrayValue":
        return [unserialize(x) for x in v.val["value"]["values"]]
    value = getattr(v, "v", None)
    return value if isinstance(value, int) else v


def unserialize(d: dict[str, Any]) -> Value:
    """Decode an element of a static array that the modifier pass left serialized."""
    if d["v"] in ("Sum", "Tuple"):
        return (d.get("tag", 0), [unserialize(x) for x in d["vs"]])
    if d["value"]["c"] == "StaticArrayValue":
        return [unserialize(x) for x in d["value"]["v"]["value"]["values"]]
    # an integer is stored as its unsigned bit pattern, as hugr's IntVal does
    payload = d["value"]["v"]
    width, value = 1 << payload["log_width"], int(payload["value"])
    return signed(value, width)


class Sim:
    """Walk a HUGR, running classical ops concretely and gates on boolean functions."""

    def __init__(self, hugr: Hugr, bdd: BDD) -> None:
        """Prepare the walk of ``hugr`` on boolean functions of ``bdd``."""
        self.hugr, self.bdd = hugr, bdd
        # the nodes of each region in order, and the values they read
        self.nodes: dict[Node, PreparedRegion] = {}
        # the blocks of a CFG that each block goes to, by tag
        self.after: dict[Node, list[Node]] = {}
        # (a & b, c) of each relative-phase CCCX not undone yet
        self.pending: list[tuple[Function, Function]] = []
        self.ancillas = self.peak = 0  # the qubits allocated now, and at most
        self.sign = bdd.false  # the inputs and outcomes where the sign is now -1
        # the BDD variables of the measurement outcomes
        self.outcomes: set[str] = set()
        self.gadgets = {
            hugr_name(temp_and): and_compute,
            hugr_name(_rtof4): rtof4_compute,
            hugr_name(_rtof4).replace("__call__", "daggered"): rtof4_uncompute,
        }
        self.ccz = hugr_name(ccz)

    def flip(self, *qubits: Function | XBasis) -> list[Function | XBasis]:
        """Flip the last qubit where all the others are 1, as X, CX and Toffoli do."""
        *controls, target = qubits
        refuse_h(controls, "a control")
        on = reduce(and_, controls, self.bdd.true)
        if isinstance(target, XBasis):
            self.sign = xor(self.sign, on & target.v)
            return list(qubits)
        return [*controls, xor(target, on)]

    def phase(self, *qubits: Value) -> list[Value]:
        """Flip the sign where all the qubits are 1, as Z, CZ and CCZ do."""
        refuse_h(qubits, "a Z or CZ")
        self.sign = xor(self.sign, reduce(and_, flat(qubits)))
        return list(qubits)

    def reset(self, q: Function | XBasis) -> list[Function]:
        """Reset a qubit to |0>, which may hold |1> or outcomes but not the inputs."""
        refuse_h([q], "a reset")
        if self.bdd.support(q) - self.outcomes:
            raise AssertionError("a qubit is reset while it depends on the inputs")
        return [self.bdd.false]

    def measure(self, q: Function | XBasis) -> list[Value]:
        """Measure a qubit, in the X basis after an H, else holding a fixed value."""
        if not isinstance(q, XBasis):
            if q not in (self.bdd.false, self.bdd.true):
                raise AssertionError("a qubit is measured while its value is not fixed")
            return [boolean(q == self.bdd.true)]
        name = f"m{len(self.outcomes)}"
        self.bdd.declare(name)
        self.outcomes.add(name)
        m = self.bdd.var(name)
        if self.sign.dag_size > 1000:
            self.bdd.reorder()
        self.sign = xor(self.sign, m & q.v)
        return [(m, [])]

    def logic(
        self, name: str, *bools: tuple[int | Function, list[Value]]
    ) -> list[tuple[int | Function, list[Value]]]:
        """Run a HUGR logic op on booleans, as boolean functions of the outcomes."""
        constants = [self.bdd.false, self.bdd.true]
        f = LOGIC[name](*(constants[b] if isinstance(b, int) else b for b, _ in bools))
        return [(constants.index(f) if f in constants else f, [])]

    def successors(self, block: Node) -> list[Node]:
        """Return the blocks of a CFG that ``block`` goes to, by tag."""
        if block not in self.after:
            ports = range(self.hugr.num_out_ports(block))
            links = [self.hugr.linked_ports(block.out(k)) for k in ports]
            self.after[block] = [next(iter(ls)).node for ls in links]
        return self.after[block]

    def join(self, block: Node) -> Node:
        """Return the first block of a CFG that every path from ``block`` reaches."""
        blocks = self.hugr.children(self.hugr[block].parent)
        backward = nx.DiGraph((s, b) for b in blocks for s in self.successors(b))
        return nx.immediate_dominators(backward, blocks[1])[block]

    def walk(self, block: Node, ins: list[Value], stop: Node) -> list[Value]:
        """Run a CFG from ``block`` until ``stop``, returning the inputs of ``stop``."""
        while block != stop:
            (tag, fields), *rest = self.run(block, ins)
            if isinstance(tag, int):
                block, ins = self.successors(block)[tag], fields + rest
                continue
            join, ends = self.join(block), []
            sign, ancillas, pending = self.sign, self.ancillas, self.pending
            for after in self.successors(block)[::-1]:
                self.sign, self.ancillas, self.pending = sign, ancillas, list(pending)
                outs = self.walk(after, fields + rest, join)
                ends.append((outs, self.sign, self.ancillas, self.pending))
            ins, self.sign, self.ancillas, self.pending = merge(tag, *ends)
            block = join
        return ins

    def prepare(self, region: Node) -> PreparedRegion:
        """Return the nodes of a region in order, and the static values they read."""
        nodes, outside = [], {}
        for node in self.hugr.sorted_region_nodes(region):
            op = self.hugr[node].op
            if isinstance(op, ops.RegisteredOp):
                op = op.ext_op
            ports = [s[0] for p, s in self.hugr.incoming_links(node) if p.offset >= 0]
            for p in ports:
                source = self.hugr[p.node]
                if isinstance(source.op, ops.Const):
                    outside[p.node.idx] = [const(source.op.val)]
                elif source.parent != region:
                    outside[p.node.idx] = [p.node]
            name = op.op_def().qualified_name() if isinstance(op, ops.ExtOp) else ""
            nodes.append((node, op, name, [(p.node.idx, p.offset) for p in ports]))
        return nodes, outside

    def call(self, f: Node, args: list[Value]) -> list[Value]:
        """Run a function, or its model if it is one of the gadgets."""
        name = self.hugr[f].op.f_name  # ty: ignore[unresolved-attribute]
        model = self.gadgets.get(name.removeprefix("__modified__").removesuffix("[]"))
        if name.replace("__modified__", "").split("[")[0] == self.ccz:
            model = Sim.phase
        try:
            if model:
                refuse_h(flat(args), "a gadget")
                return model(self, *args)
            return self.run(f, args)
        except Exception as error:
            error.add_note(f"in {name}")
            raise

    def run(self, region: Node, ins: list[Value]) -> list[Value]:
        """Evaluate a dataflow region and return what reaches its Output node."""
        if region not in self.nodes:
            self.nodes[region] = self.prepare(region)
        nodes, outside = self.nodes[region]
        env = dict(outside)  # the outputs of each node, by node index
        for node, op, name, sources in nodes:
            args = [env[n][k] for n, k in sources]
            match type(op):
                case ops.Input:
                    outs = ins
                case ops.Output:
                    result, outs = args, []
                case ops.Const:
                    continue
                case ops.LoadConst | ops.LoadFunc:
                    outs = args
                case ops.Call:
                    outs = self.call(args[-1], args[:-1])
                case ops.CallIndirect:
                    outs = self.call(args[0], args[1:])
                case ops.MakeTuple:
                    outs = [(0, args)]
                case ops.UnpackTuple:
                    outs = args[0][1]
                case ops.Tag:
                    outs = [(op.tag, args)]
                case ops.Conditional:
                    (tag, fields), *rest = args
                    if not isinstance(tag, int):
                        raise NotImplementedError(
                            "a conditional depends on a measurement outcome"
                        )
                    outs = self.run(self.hugr.children(node)[tag], fields + rest)
                case ops.TailLoop:
                    tag, outs = 0, args
                    while not tag:
                        (tag, fields), *rest = self.run(node, outs)
                        if not isinstance(tag, int):
                            raise NotImplementedError(
                                "a loop depends on a measurement outcome"
                            )
                        outs = fields + rest
                case ops.CFG:
                    block, exit_block = self.hugr.children(node)[:2]
                    outs = self.walk(block, args, exit_block)
                case ops.ExtOp:
                    kind = name.removeprefix("collections.borrow_arr.")
                    gate = name.removeprefix("tket.quantum.")
                    if kind == "discard_all_borrowed":
                        assert all(x is None for x in args[0]), "an array is not empty"
                    elif kind in ("borrow", "get", "set", "return"):
                        arr, i = args[:2]
                        assert i < len(arr), "an array index is out of range"
                        if kind == "return":
                            assert arr[i] is None, "an array slot is full"
                        else:
                            assert arr[i] is not None, "an array slot is empty"
                    self.ancillas += COUNT.get(name, 0)
                    self.peak = max(self.peak, self.ancillas)
                    if name == "tket.quantum.QAlloc":
                        outs = [self.bdd.false]
                    elif name == "collections.borrow_arr.new_all_borrowed":
                        outs = [[None] * op.args[0].n]
                    elif gate in ("X", "CX", "Toffoli"):
                        outs = self.flip(*args)
                    elif gate in ("Z", "CZ"):
                        outs = self.phase(*args)
                    elif gate == "Reset":
                        outs = self.reset(*args)
                    elif gate == "MeasureFree":
                        outs = self.measure(*args)
                    elif name in LOGIC:
                        outs = self.logic(name, *args)
                    elif name in INT_ARITHMETIC:
                        outs = int_arithmetic(name, op.args[0].n, args)
                    elif name in OPS:
                        outs = OPS[name](*args) or []
                    else:
                        raise NotImplementedError(f"op {name}")
                case _:
                    raise NotImplementedError(f"HUGR op {type(op).__name__}")
            env[node.idx] = outs
        return result
