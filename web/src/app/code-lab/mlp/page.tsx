import type { Metadata } from "next";
import { Suspense } from "react";
import { MlpCodeLab } from "@/codelab/mlp/MlpCodeLab";
import { TopicNav } from "@/components/layout/TopicNav";

export const metadata: Metadata = { title: "Code Lab — MLP and backpropagation" };

export default function MlpCodeLabPage() {
  return (
    <div className="mx-auto max-w-[1440px] px-4 pb-16 pt-4 sm:px-6">
      <TopicNav topic="mlp" current="codeLab" />
      <div className="mt-4 mb-2">
        <h1 className="font-serif text-3xl font-semibold tracking-tight">Backpropagation, executed</h1>
        <p className="mt-1 max-w-3xl text-[15px] text-fg-2">
          A one-hidden-layer network with backpropagation written out in NumPy, and the same network in PyTorch, where autograd computes the gradients. Both start from the same weights; every gradient is checked in your browser against the formulas.
        </p>
      </div>
      <p className="mb-3 text-[13px] text-fg-2">
        <b className="font-medium text-fg">Use it:</b> pick an implementation → edit the boxed numbers → <b className="font-medium text-fg">Run</b> → step with ← / →, or jump to a step.
      </p>
      <Suspense fallback={<div className="py-16 text-center text-sm text-fg-3">Loading Code Lab…</div>}>
        <MlpCodeLab />
      </Suspense>
    </div>
  );
}
