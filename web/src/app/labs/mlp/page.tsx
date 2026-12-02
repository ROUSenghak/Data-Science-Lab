import type { Metadata } from "next";
import { TopicNav } from "@/components/layout/TopicNav";
import { MlpLab } from "@/labs/mlp/MlpLab";

export const metadata: Metadata = { title: "MLP playground" };

export default function MlpLabPage() {
  return (
    <div className="mx-auto max-w-7xl px-4 pb-20 pt-4 sm:px-6">
      <TopicNav topic="mlp" current="playground" />
      <h1 className="mt-4 font-serif text-3xl font-semibold tracking-tight">MLP and backpropagation playground</h1>
      <p className="mt-1 mb-6 max-w-3xl text-[15px] text-fg-2">
        What do hidden units learn, how does a gradient travel back through the network, and why do the initial weights and the learning rate decide whether training works at all?
      </p>
      <MlpLab />
    </div>
  );
}
