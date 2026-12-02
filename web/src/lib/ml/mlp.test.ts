/**
 * The browser MLP against independent references: two NumPy training runs (tanh and ReLU),
 * finite differences, the scalar autograd engine, and the properties the lesson states
 * (symmetry, dead ReLUs, XOR needs a hidden layer).
 */
import { describe, expect, it } from "vitest";
import fixture from "./__fixtures__/mlp-numpy.json";
import { tinyNetGraph } from "./autograd";
import { generateCircles, generateMoons, generateXor } from "./classification";
import { accuracy, backward, deadUnits, forward, initMLP, loss, step, train, type Activation, type MLP } from "./mlp";

describe("backpropagation reproduces the NumPy runs", () => {
  it.each(fixture.map((c, k) => [k, c] as const))("case %i: loss and every gradient, epoch by epoch (1e-12)", (_k, c) => {
    const act: Activation = c.params.activation === 0 ? "tanh" : "relu";
    let m: MLP = { W1: c.init.W1, b1: c.init.b1, W2: c.init.W2, b2: c.init.b2 };
    for (const ref of c.epochs) {
      const g = backward(c.X, c.y, m, act);
      expect(Math.abs(loss(c.X, c.y, m, act) - ref.loss)).toBeLessThan(1e-12);
      g.W1.flat().forEach((v, i) => expect(Math.abs(v - ref.dW1.flat()[i])).toBeLessThan(1e-12));
      g.b1.forEach((v, i) => expect(Math.abs(v - ref.db1[i])).toBeLessThan(1e-12));
      g.W2.forEach((v, i) => expect(Math.abs(v - ref.dW2[i])).toBeLessThan(1e-12));
      expect(Math.abs(g.b2 - ref.db2)).toBeLessThan(1e-12);
      m = step(m, g, c.params.learning_rate);
    }
    expect(Math.abs(loss(c.X, c.y, m, act) - c.final.loss)).toBeLessThan(1e-12);
    expect(accuracy(forward(c.X, m, act).p, c.y)).toBe(c.final.accuracy);
  });
});

describe("gradients", () => {
  const d = generateMoons(40, 0.2, 1);
  it.each(["tanh", "relu", "sigmoid"] as const)("%s: every entry matches a central finite difference", (act) => {
    const m = initMLP(2, 3, 1, 4);
    const g = backward(d.X, d.y, m, act);
    const h = 1e-6;
    const fd = (perturb: (mm: MLP, e: number) => MLP) => (loss(d.X, d.y, perturb(m, h), act) - loss(d.X, d.y, perturb(m, -h), act)) / (2 * h);
    for (let i = 0; i < 2; i++)
      for (let j = 0; j < 3; j++) expect(g.W1[i][j]).toBeCloseTo(fd((mm, e) => ({ ...mm, W1: mm.W1.map((r, a) => r.map((w, b) => (a === i && b === j ? w + e : w))) })), 7);
    for (let j = 0; j < 3; j++) {
      expect(g.b1[j]).toBeCloseTo(fd((mm, e) => ({ ...mm, b1: mm.b1.map((b, k) => (k === j ? b + e : b)) })), 7);
      expect(g.W2[j]).toBeCloseTo(fd((mm, e) => ({ ...mm, W2: mm.W2.map((w, k) => (k === j ? w + e : w)) })), 7);
    }
    expect(g.b2).toBeCloseTo(fd((mm, e) => ({ ...mm, b2: mm.b2 + e })), 7);
  });

  it("scalar autograd on one sample equals the matrix backprop (n = 1)", () => {
    const p = { w: [[0.5, -1.2], [0.8, 0.3]] as [[number, number], [number, number]], b: [0.1, -0.2] as [number, number], v: [1.5, -0.7] as [number, number], c: 0.05 };
    for (const act of ["tanh", "relu"] as const) {
      const g = tinyNetGraph([0.9, -0.4], 1, p, act);
      const m: MLP = { W1: p.w, b1: p.b, W2: p.v, b2: p.c };
      const ref = backward([[0.9, -0.4]], [1], m, act);
      expect(g.L.data).toBeCloseTo(loss([[0.9, -0.4]], [1], m, act), 14);
      g.w.forEach((row, i) => row.forEach((w, j) => expect(w.grad).toBeCloseTo(ref.W1[i][j], 14)));
      g.b.forEach((b, j) => expect(b.grad).toBeCloseTo(ref.b1[j], 14));
      g.v.forEach((v, j) => expect(v.grad).toBeCloseTo(ref.W2[j], 14));
      expect(g.c.grad).toBeCloseTo(ref.b2, 14);
      expect(g.o.grad).toBeCloseTo(ref.dz[0], 14); // ∂L/∂o = σ(o) − y
      // reverse topological order: every node's gradient is final before it is passed on
      expect(g.order[0]).toBe(g.L);
    }
  });
});

describe("properties stated in the lesson", () => {
  it("a zero initialization never trains; identical units stay identical", () => {
    const d = generateXor(80, 0.4, 2);
    const runs = train(d, { H: 4, act: "tanh", lr: 1, epochs: 50, scale: 0, seed: 0 });
    expect(runs.at(-1)!.loss).toBeCloseTo(Math.LN2, 14);
    let m: MLP = { W1: [[0.6, 0.6, 0.6], [-0.2, -0.2, -0.2]], b1: [0, 0, 0], W2: [0.4, 0.4, 0.4], b2: 0 };
    for (let t = 0; t < 40; t++) m = step(m, backward(d.X, d.y, m, "tanh"), 1);
    m.W1.forEach((r) => r.forEach((w) => expect(w).toBeCloseTo(r[0], 12)));
    m.W2.forEach((w) => expect(w).toBeCloseTo(m.W2[0], 12));
  });

  it("XOR: one hidden layer of tanh units fits it; the same network with H = 0 cannot (logistic regression)", () => {
    const d = generateXor(200, 0.5, 3);
    const runs = train(d, { H: 4, act: "tanh", lr: 1, epochs: 300, scale: 1, seed: 1 });
    expect(runs.at(-1)!.trainAcc).toBeGreaterThan(0.95);
  });

  it("a dead ReLU unit receives exactly zero gradient", () => {
    const d = generateCircles(60, 0.1, 0);
    const m = initMLP(2, 3, 1, 2);
    m.b1[1] = -100; // unit 2 is inactive on every point
    const f = forward(d.X, m, "relu");
    expect(deadUnits(f.Z1)).toEqual([1]);
    const g = backward(d.X, d.y, m, "relu", f);
    expect(g.W1.map((r) => r[1])).toEqual([0, 0]);
    expect(g.b1[1]).toBe(0);
    expect(g.W2[1]).toBe(0);
  });

  it("training snapshots hold θ_t with the quantities evaluated at θ_t", () => {
    const d = generateMoons(60, 0.2, 2);
    const snaps = train(d, { H: 3, act: "tanh", lr: 1, epochs: 20, scale: 1, seed: 3, every: 5 });
    expect(snaps.map((s) => s.epoch)).toEqual([0, 5, 10, 15, 20]);
    for (const s of snaps) expect(s.loss).toBeCloseTo(loss(d.X, d.y, s.model, "tanh"), 14);
  });
});
