"use client";

import { useMemo, useState } from "react";
import { usePlayback } from "@/components/anim/hooks";
import { PlaybackBar } from "@/components/anim/PlaybackBar";
import { SketchArrow, SketchEllipse, SketchFigure, SketchLabel } from "@/components/diagram/Sketch";
import { Tex, TexBlock } from "@/components/math/Tex";
import { Segmented } from "@/components/ui/controls";
import type { SpeedDef } from "@/lib/anim/playback";
import { fmt, texNum } from "@/lib/format";
import { tinyNetGraph, type Value } from "@/lib/ml/autograd";
import { TINY } from "./tiny";

const SPEEDS: Record<"slow" | "normal", SpeedDef> = { slow: { label: "slow", interval: 2200, stride: 1 }, normal: { label: "normal", interval: 1300, stride: 1 } };

/** Stages of the backward pass: which gradients are final after each one. */
const STAGES = ["forward only", "∂L/∂L", "∂L/∂o", "∂L/∂v, ∂L/∂c", "∂L/∂h", "∂L/∂z", "∂L/∂w, ∂L/∂b"] as const;

const t = (v: number, d = 3) => texNum(v, d, true);

/**
 * Backpropagation on one sample through a 2-2-1 network, node by node. Values (forward) and
 * gradients (backward) are those of the scalar autograd engine (lib/ml/autograd.ts), which the
 * tests check against the matrix backpropagation of lib/ml/mlp.ts.
 */
export function BackpropGraph() {
  const [k, setK] = useState(0);
  const [act, setAct] = useState<"tanh" | "relu">("tanh");
  const s = TINY.samples[k];
  const g = useMemo(() => tinyNetGraph(s.x, s.y, TINY.params, act), [s, act]);
  const pb = usePlayback(STAGES.length, { speeds: SPEEDS, initialSpeed: "normal", resetKey: g });
  const st = pb.index;
  const shown = (stage: number) => st >= stage;
  const phi = act === "tanh" ? "\\tanh" : "\\operatorname{ReLU}";
  const dphi = (j: number) => (act === "tanh" ? 1 - g.h[j].data ** 2 : g.z[j].data > 0 ? 1 : 0);

  const node = (v: Value, stage: number, cx: number, cy: number, name: string, tone: "op" | "data" = "op") => (
    <SketchEllipse key={name} id={`bg-${name}`} cx={cx} cy={cy} rx={52} ry={30} tone={tone}>
      <span className="text-[12.5px] leading-tight">
        <Tex>{`${name} = ${texNum(v.data, 3)}`}</Tex>
        {tone !== "data" && (
          <span className={`block text-[11.5px] ${shown(stage) ? "text-sem-grad" : "text-fg-3 opacity-40"}`}>
            {shown(stage) ? <>∂L/∂· = {fmt(v.grad, 3)}</> : "∂L/∂· = ?"}
          </span>
        )}
      </span>
    </SketchEllipse>
  );
  const edge = (id: string, from: [number, number], to: [number, number], label: string, value: Value, stage: number, at: [number, number]) => (
    <SketchArrow
      id={id}
      points={[{ x: from[0], y: from[1] }, { x: to[0], y: to[1] }]}
      label={
        <span className="text-[14px] leading-tight">
          {label} = {fmt(value.data, 2)}
          {shown(stage) && <span className="block text-sem-grad">∂ {fmt(value.grad, 3)}</span>}
        </span>
      }
      labelAt={{ x: at[0], y: at[1] }}
      labelSize={[104, 44]}
    />
  );

  const eq: Record<number, string> = {
    0: `\\text{forward: } z_j = w_{1j}x_1 + w_{2j}x_2 + b_j,\\ h_j = ${phi}(z_j),\\ o = v_1h_1 + v_2h_2 + c,\\ L = \\log(1+e^{o}) - y\\,o = ${texNum(g.L.data, 4)}`,
    1: "\\frac{\\partial L}{\\partial L} = 1",
    2: `\\frac{\\partial L}{\\partial o} = \\sigma(o) - y = ${texNum(1 / (1 + Math.exp(-g.o.data)), 4)} - ${s.y} = ${texNum(g.o.grad, 4)}`,
    3: `\\frac{\\partial L}{\\partial v_j} = \\frac{\\partial L}{\\partial o}\\,h_j:\\ ${t(g.o.grad)}\\cdot${t(g.h[0].data)} = ${texNum(g.v[0].grad, 4)},\\quad \\frac{\\partial L}{\\partial c} = \\frac{\\partial L}{\\partial o} = ${texNum(g.c.grad, 4)}`,
    4: `\\frac{\\partial L}{\\partial h_j} = \\frac{\\partial L}{\\partial o}\\,v_j:\\ ${t(g.o.grad)}\\cdot${t(TINY.params.v[0])} = ${texNum(g.h[0].grad, 4)},\\quad ${t(g.o.grad)}\\cdot${t(TINY.params.v[1])} = ${texNum(g.h[1].grad, 4)}`,
    5: `\\frac{\\partial L}{\\partial z_j} = \\frac{\\partial L}{\\partial h_j}\\,${phi}'(z_j):\\ ${t(g.h[0].grad)}\\cdot${t(dphi(0))} = ${texNum(g.z[0].grad, 4)},\\quad ${t(g.h[1].grad)}\\cdot${t(dphi(1))} = ${texNum(g.z[1].grad, 4)}`,
    6: `\\frac{\\partial L}{\\partial w_{ij}} = \\frac{\\partial L}{\\partial z_j}\\,x_i:\\ \\frac{\\partial L}{\\partial w_{11}} = ${t(g.z[0].grad)}\\cdot${t(s.x[0])} = ${texNum(g.w[0][0].grad, 4)},\\quad \\frac{\\partial L}{\\partial b_j} = \\frac{\\partial L}{\\partial z_j}`,
  };

  return (
    <div className="space-y-2">
      <div className="flex flex-wrap items-center gap-3">
        <Segmented ariaLabel="Sample" value={String(k)} onChange={(v) => setK(Number(v))} options={TINY.samples.map((q, i) => ({ value: String(i), label: `x = (${q.x.join(", ")}), y = ${q.y}` }))} />
        <Segmented ariaLabel="Activation" value={act} onChange={setAct} options={[{ value: "tanh", label: "tanh" }, { value: "relu", label: "ReLU" }]} />
      </div>
      <PlaybackBar pb={pb} speeds={[{ value: "slow", label: "slow" }, { value: "normal", label: "normal" }]} scrubLabel="Backward stage" status={`${st}/${STAGES.length - 1} · ${STAGES[st]}`} />
      <SketchFigure
        width={800}
        height={300}
        minWidth={640}
        title="Computational graph of a 2-2-1 network on one sample"
        description="Inputs x1 and x2 feed two hidden units through four weights and two biases; their outputs feed the output logit o through two weights and a bias; the loss L compares o with the label. Forward values are written in every node; during the backward pass each node's gradient ∂L/∂node appears in reverse order, from L back to the weights."
        legend={["data", "op", "grad"]}
      >
        {node(g.x1, 99, 70, 80, "x_1", "data")}
        {node(g.x2, 99, 70, 220, "x_2", "data")}
        {node(g.z[0], 5, 300, 80, "z_1")}
        {node(g.z[1], 5, 300, 220, "z_2")}
        {node(g.h[0], 4, 450, 80, "h_1")}
        {node(g.h[1], 4, 450, 220, "h_2")}
        {node(g.o, 2, 620, 150, "o")}
        {node(g.L, 1, 745, 150, "L")}
        {edge("e11", [123, 78], [247, 78], "w₁₁", g.w[0][0], 6, [140, 36])}
        {edge("e12", [118, 98], [252, 206], "w₁₂", g.w[0][1], 6, [128, 112])}
        {edge("e21", [118, 202], [252, 96], "w₂₁", g.w[1][0], 6, [190, 152])}
        {edge("e22", [123, 222], [247, 222], "w₂₂", g.w[1][1], 6, [140, 228])}
        <SketchArrow id="ez1" points={[{ x: 353, y: 80 }, { x: 397, y: 80 }]} label={<span className="text-[14px]">φ</span>} labelAt={{ x: 362, y: 54 }} labelSize={[30, 22]} />
        <SketchArrow id="ez2" points={[{ x: 353, y: 220 }, { x: 397, y: 220 }]} label={<span className="text-[14px]">φ</span>} labelAt={{ x: 362, y: 194 }} labelSize={[30, 22]} />
        {edge("ev1", [500, 92], [575, 132], "v₁", g.v[0], 3, [470, 116])}
        {edge("ev2", [500, 208], [575, 168], "v₂", g.v[1], 3, [470, 150])}
        <SketchArrow id="eo" points={[{ x: 673, y: 150 }, { x: 692, y: 150 }]} />
        <SketchLabel x={256} y={262} w={420} h={30} note>
          biases b₁ = {fmt(TINY.params.b[0], 2)}, b₂ = {fmt(TINY.params.b[1], 2)}, c = {fmt(TINY.params.c, 2)}
          {shown(6) && <> · ∂L/∂b = ({fmt(g.b[0].grad, 3)}, {fmt(g.b[1].grad, 3)})</>}
          {shown(3) && <> · ∂L/∂c = {fmt(g.c.grad, 3)}</>}
        </SketchLabel>
      </SketchFigure>
      <div className="min-h-[3.5rem] overflow-x-auto rounded-md bg-surface-2 px-3 py-1">
        <TexBlock>{eq[st]}</TexBlock>
      </div>
      <p className="text-[12px] text-fg-3">
        Each gradient is the gradient of the node after it times a local derivative, so the backward pass visits the graph in reverse and reuses every result. Computed in your browser by a scalar autograd engine; the tests check it against the matrix backpropagation and finite differences.
      </p>
    </div>
  );
}
