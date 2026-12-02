import type { Metadata } from "next";
import Link from "next/link";
import { TopicCatalogue } from "@/components/layout/TopicCatalogue";
import { PLANNED, topicBySlug } from "@/content/curriculum";

export const metadata: Metadata = { title: "Learn" };

export default function LearnPage() {
  return (
    <div className="mx-auto max-w-4xl px-4 pb-20 pt-8 sm:px-6">
      <h1 className="font-serif text-3xl font-semibold tracking-tight">Learn</h1>
      <p className="mt-1 max-w-2xl text-[15px] text-fg-2">
        Each lesson derives the method, states its assumptions and shows where it fails. The Playground and the Code Lab of the same topic are one click away.
      </p>
      <div className="mt-8">
        <TopicCatalogue emphasis="learn" />
      </div>

      <details className="group mt-12">
        <summary className="cursor-pointer list-none text-sm font-medium text-fg-2 hover:text-fg [&::-webkit-details-marker]:hidden">
          <span className="mr-1 inline-block transition-transform group-open:rotate-90" aria-hidden>
            ›
          </span>
          Planned curriculum
        </summary>
        <p className="mt-2 text-[13.5px] text-fg-3">The order in which topics will be added. Only the linked topics exist so far.</p>
        <div className="mt-4 grid gap-x-10 gap-y-5 sm:grid-cols-2">
          {PLANNED.map((m) => (
            <div key={m.title}>
              <h2 className="text-[13px] font-semibold text-fg-2">{m.title}</h2>
              <ul className="mt-1 space-y-0.5 text-[13.5px] text-fg-3">
                {m.topics.map((t) => {
                  if (typeof t === "string") return <li key={t}>{t}</li>;
                  const topic = topicBySlug(t.published);
                  return (
                    <li key={t.published}>
                      <Link href={topic.learn} className="text-accent hover:underline">
                        {topic.title}
                      </Link>
                    </li>
                  );
                })}
              </ul>
            </div>
          ))}
        </div>
      </details>
    </div>
  );
}
