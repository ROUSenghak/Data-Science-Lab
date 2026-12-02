import Link from "next/link";
import type { ReactNode } from "react";
import { TopicNav } from "@/components/layout/TopicNav";
import { Tex } from "@/components/math/Tex";
import { topicBySlug } from "@/content/curriculum";
import { ExecutionBadge, Expand } from "./primitives";

/** Shared building blocks of the long-form lesson pages. */

export const Lead = ({ children }: { children: ReactNode }) => <p className="max-w-[68ch] text-[16.5px] leading-relaxed text-fg-2">{children}</p>;

/** Page frame of a lesson: topic navigation, title, prerequisites, article and table of contents. */
export function LessonLayout({ topic, prerequisites, children, next }: { topic: string; prerequisites: string; children: ReactNode; next?: ReactNode }) {
  const t = topicBySlug(topic);
  return (
    <div className="mx-auto max-w-7xl px-4 pb-24 pt-4 sm:px-6">
      <TopicNav topic={topic} current="learn" />
      <div className="grid gap-10 lg:grid-cols-[minmax(0,1fr)_200px]">
        <article className="min-w-0 max-w-4xl">
          <header className="mt-6">
            <h1 className="font-serif text-4xl font-semibold tracking-tight">{t.title}</h1>
            <p className="mt-2 text-[15px] text-fg-3">Prerequisites: {prerequisites}</p>
          </header>
          {children}
          {next && (
            <nav className="mt-14 flex flex-wrap justify-between gap-3 border-t border-line pt-5 text-sm" aria-label="Lesson navigation">
              {next}
            </nav>
          )}
        </article>
        <aside className="hidden lg:block">
          <nav aria-label="On this page" className="sticky top-20 mt-6 text-[13px]">
            <div className="mb-2 font-medium text-fg-2">On this page</div>
            <ul className="space-y-1.5 border-l border-line">
              {t.sections.map((s) => (
                <li key={s.id}>
                  <a href={`#${s.id}`} className="-ml-px block border-l border-transparent pl-3 text-fg-3 hover:border-fg-2 hover:text-fg">
                    {s.title}
                  </a>
                </li>
              ))}
            </ul>
          </nav>
        </aside>
      </div>
    </div>
  );
}

/**
 * An interactive figure in the text. Rules above and below instead of a card, so the controls and
 * plots inside are not boxed twice; the caption names the question the figure answers.
 */
export function Figure({ title, children, kind = "browser" }: { title: ReactNode; children: ReactNode; kind?: "browser" | "python" }) {
  return (
    <figure className="my-10 border-y border-line py-5">
      <figcaption className="mb-4 flex flex-wrap items-baseline justify-between gap-2">
        <span className="font-serif text-[17px] font-semibold tracking-tight text-fg">{title}</span>
        <ExecutionBadge kind={kind} />
      </figcaption>
      {children}
    </figure>
  );
}

/** "Try it" pointer to the full experiment in the playground, instead of repeating it in the lesson. */
export function TryIt({ href, children }: { href: string; children: ReactNode }) {
  return (
    <p className="my-4 border-l-2 border-sem-hyper pl-3 text-[14.5px] text-fg-2">
      <span className="font-medium text-fg">Experiment: </span>
      {children}{" "}
      <Link href={href} className="text-accent underline underline-offset-2">
        Open in the playground →
      </Link>
    </p>
  );
}

export function Exercise({ n, children, solution }: { n: number; children: ReactNode; solution: ReactNode }) {
  return (
    <li className="border-t border-line py-4">
      <div className="flex gap-3">
        <span className="font-mono text-sm text-fg-3">{n}.</span>
        <div className="prose-lab min-w-0 flex-1">
          {children}
          <Expand title="Solution">{solution}</Expand>
        </div>
      </div>
    </li>
  );
}

/* ------------------------------------------------------------------ model specification */

/** Roles of quantities, with the semantic colours of the diagrams (globals.css --sem-*). */
export type Role = "data" | "param" | "hyper" | "computed" | "grad";

const ROLE: Record<Role, { label: string; cls: string }> = {
  data: { label: "observed data", cls: "text-sem-data border-sem-data" },
  param: { label: "estimated parameter", cls: "text-sem-param border-sem-param" },
  hyper: { label: "hyperparameter", cls: "text-sem-hyper border-sem-hyper" },
  computed: { label: "computed", cls: "text-sem-op border-sem-op" },
  grad: { label: "gradient", cls: "text-sem-grad border-sem-grad border-dashed" },
};

export const RoleTag = ({ role }: { role: Role }) => <span className={`inline-block whitespace-nowrap rounded-sm border px-1 text-[11.5px] leading-[1.35] ${ROLE[role].cls}`}>{ROLE[role].label}</span>;

export interface SpecRow {
  symbol: string;
  name: string;
  shape: string;
  role: Role;
  /** How the value is obtained: given, chosen, initialized, computed in the forward pass, optimized… */
  how: ReactNode;
}

/** Every quantity of a model with its shape and role: what is given, chosen, optimized or computed. */
export function SpecTable({ rows, caption }: { rows: SpecRow[]; caption?: ReactNode }) {
  return (
    <div className="my-5 overflow-x-auto">
      <table className="w-full text-left text-[14px]">
        {caption && <caption className="mb-1 text-left text-[13px] text-fg-3">{caption}</caption>}
        <thead className="border-b border-line text-[12px] text-fg-3">
          <tr>
            <th className="py-1.5 pr-3 font-medium">Symbol</th>
            <th className="py-1.5 pr-3 font-medium">Quantity</th>
            <th className="py-1.5 pr-3 font-medium">Shape</th>
            <th className="py-1.5 pr-3 font-medium">Role</th>
            <th className="py-1.5 font-medium">Obtained by</th>
          </tr>
        </thead>
        <tbody className="divide-y divide-line align-top">
          {rows.map((r) => (
            <tr key={r.symbol + r.name}>
              <td className="py-1.5 pr-3">
                <Tex>{r.symbol}</Tex>
              </td>
              <td className="py-1.5 pr-3 text-fg-2">{r.name}</td>
              <td className="whitespace-nowrap py-1.5 pr-3">
                <Tex>{r.shape}</Tex>
              </td>
              <td className="py-1.5 pr-3">
                <RoleTag role={r.role} />
              </td>
              <td className="py-1.5 text-[13.5px] text-fg-2">{r.how}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
