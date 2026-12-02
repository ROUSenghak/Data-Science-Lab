/**
 * Reverse-mode automatic differentiation on scalars: every operation records its inputs and the
 * local derivative, and backward() applies the chain rule in reverse topological order. Small on
 * purpose: it exists to show, node by node, what loss.backward() does for a tiny network.
 */
export class Value {
  grad = 0;
  constructor(
    public data: number,
    public readonly parents: { v: Value; local: number }[] = [],
    public readonly op = "",
    public label = "",
  ) {}

  add(o: Value | number) {
    const b = o instanceof Value ? o : new Value(o);
    return new Value(this.data + b.data, [{ v: this, local: 1 }, { v: b, local: 1 }], "+");
  }
  mul(o: Value | number) {
    const b = o instanceof Value ? o : new Value(o);
    return new Value(this.data * b.data, [{ v: this, local: b.data }, { v: b, local: this.data }], "×");
  }
  tanh() {
    const t = Math.tanh(this.data);
    return new Value(t, [{ v: this, local: 1 - t * t }], "tanh");
  }
  relu() {
    return new Value(Math.max(0, this.data), [{ v: this, local: this.data > 0 ? 1 : 0 }], "ReLU");
  }
  /** Cross-entropy of a logit against label y: softplus(z) − y z, with derivative σ(z) − y. */
  bce(y: number) {
    const z = this.data;
    const sp = z > 0 ? z + Math.log1p(Math.exp(-z)) : Math.log1p(Math.exp(z));
    const s = z >= 0 ? 1 / (1 + Math.exp(-z)) : Math.exp(z) / (1 + Math.exp(z));
    return new Value(sp - y * z, [{ v: this, local: s - y }], "BCE");
  }
  named(label: string) {
    this.label = label;
    return this;
  }

  /** Nodes in topological order (every node after its parents). */
  topo(): Value[] {
    const seen = new Set<Value>();
    const order: Value[] = [];
    const visit = (v: Value) => {
      if (seen.has(v)) return;
      seen.add(v);
      v.parents.forEach((p) => visit(p.v));
      order.push(v);
    };
    visit(this);
    return order;
  }

  /** Fill .grad = ∂this/∂node for every node; returns the reverse order in which gradients were finalized. */
  backward(): Value[] {
    const order = this.topo();
    order.forEach((v) => (v.grad = 0));
    this.grad = 1;
    const rev = [...order].reverse();
    for (const v of rev) for (const p of v.parents) p.v.grad += v.grad * p.local;
    return rev;
  }
}

/**
 * The 2-2-1 network of the lesson on one sample, as a graph of named scalars:
 * zⱼ = w₁ⱼx₁ + w₂ⱼx₂ + bⱼ, hⱼ = φ(zⱼ), o = v₁h₁ + v₂h₂ + c, L = BCE(o, y).
 */
export function tinyNetGraph(x: [number, number], y: number, p: { w: [[number, number], [number, number]]; b: [number, number]; v: [number, number]; c: number }, act: "tanh" | "relu" = "tanh") {
  const x1 = new Value(x[0]).named("x₁");
  const x2 = new Value(x[1]).named("x₂");
  const w = p.w.map((row, i) => row.map((v, j) => new Value(v).named(`w${i + 1}${j + 1}`)));
  const b = p.b.map((v, j) => new Value(v).named(`b${j + 1}`));
  const v = p.v.map((vv, j) => new Value(vv).named(`v${j + 1}`));
  const c = new Value(p.c).named("c");
  const z = [0, 1].map((j) => x1.mul(w[0][j]).add(x2.mul(w[1][j])).add(b[j]).named(`z${j + 1}`));
  const h = z.map((zj, j) => (act === "tanh" ? zj.tanh() : zj.relu()).named(`h${j + 1}`));
  const o = h[0].mul(v[0]).add(h[1].mul(v[1])).add(c).named("o");
  const L = o.bce(y).named("L");
  const order = L.backward();
  return { x1, x2, w, b, v, c, z, h, o, L, order };
}
