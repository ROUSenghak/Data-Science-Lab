import type { Metadata } from "next";
import { TopicNav } from "@/components/layout/TopicNav";
import { KMeansLab } from "@/labs/k-means/KMeansLab";

export const metadata: Metadata = { title: "K-Means playground" };

export default function KMeansLabPage() {
  return (
    <div className="mx-auto max-w-7xl px-4 pb-20 pt-4 sm:px-6">
      <TopicNav topic="k-means" current="playground" />
      <h1 className="mt-4 font-serif text-3xl font-semibold tracking-tight">K-Means playground</h1>
      <p className="mt-1 mb-6 max-w-3xl text-[15px] text-fg-2">
        Why does each half-step lower J, why do different starts end in different places, how should K be chosen, and on which data does K-Means fail?
      </p>
      <KMeansLab />
    </div>
  );
}
