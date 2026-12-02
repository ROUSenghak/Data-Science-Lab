import type { Metadata } from "next";
import { TopicNav } from "@/components/layout/TopicNav";
import { LinearRegressionLab } from "@/labs/linear-regression/LinearRegressionLab";

export const metadata: Metadata = { title: "Linear regression playground" };

export default function LinearRegressionLabPage() {
  return (
    <div className="mx-auto max-w-7xl px-4 pb-20 pt-4 sm:px-6">
      <TopicNav topic="linear-regression" current="playground" />
      <h1 className="mt-4 font-serif text-3xl font-semibold tracking-tight">Linear regression playground</h1>
      <p className="mt-1 mb-6 max-w-3xl text-[15px] text-fg-2">
        How does the loss respond to a line, how does gradient descent move on it, when does it diverge, and what do outliers, curvature and real data do to the fit?
      </p>
      <LinearRegressionLab />
    </div>
  );
}
