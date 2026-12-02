import type { Metadata } from "next";
import { TopicNav } from "@/components/layout/TopicNav";
import { LogisticRegressionLab } from "@/labs/logistic-regression/LogisticRegressionLab";

export const metadata: Metadata = { title: "Logistic regression playground" };

export default function LogisticRegressionLabPage() {
  return (
    <div className="mx-auto max-w-7xl px-4 pb-20 pt-4 sm:px-6">
      <TopicNav topic="logistic-regression" current="playground" />
      <h1 className="mt-4 font-serif text-3xl font-semibold tracking-tight">Logistic regression playground</h1>
      <p className="mt-1 mb-6 max-w-3xl text-[15px] text-fg-2">
        How does the decision boundary form during training, how should a threshold be chosen on real data, and when do a line and a probability stop being enough?
      </p>
      <LogisticRegressionLab />
    </div>
  );
}
