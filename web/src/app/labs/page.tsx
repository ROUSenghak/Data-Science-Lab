import type { Metadata } from "next";
import { TopicCatalogue } from "@/components/layout/TopicCatalogue";

export const metadata: Metadata = { title: "Playground" };

export default function PlaygroundIndex() {
  return (
    <div className="mx-auto max-w-4xl px-4 pb-20 pt-8 sm:px-6">
      <h1 className="font-serif text-3xl font-semibold tracking-tight">Playground</h1>
      <p className="mt-1 max-w-2xl text-[15px] text-fg-2">
        Experiments built around one question each: what changes when you change the learning rate, the initialization, K or the data? Everything is computed in your browser by a TypeScript implementation that is tested against NumPy.
      </p>
      <div className="mt-8">
        <TopicCatalogue emphasis="playground" />
      </div>
    </div>
  );
}
