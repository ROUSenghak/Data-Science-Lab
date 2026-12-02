import type { Metadata } from "next";
import { TopicCatalogue } from "@/components/layout/TopicCatalogue";

export const metadata: Metadata = { title: "Code Lab" };

export default function CodeLabIndex() {
  return (
    <div className="mx-auto max-w-4xl px-4 pb-20 pt-8 sm:px-6">
      <h1 className="font-serif text-3xl font-semibold tracking-tight">Code Lab</h1>
      <p className="mt-1 max-w-2xl text-[15px] text-fg-2">
        Real Python, executed on the lab server and replayed line by line. You choose a predefined script and edit its numeric parameters; the equations and plots show the values that the run actually produced.
      </p>
      <div className="mt-8">
        <TopicCatalogue emphasis="codeLab" />
      </div>
    </div>
  );
}
