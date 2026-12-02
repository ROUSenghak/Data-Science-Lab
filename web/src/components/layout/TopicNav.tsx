import Link from "next/link";
import { topicBySlug, type Environment } from "@/content/curriculum";

const ENVS: { env: Environment; label: string; hint: string }[] = [
  { env: "learn", label: "Learn", hint: "theory" },
  { env: "playground", label: "Playground", hint: "in the browser" },
  { env: "codeLab", label: "Code Lab", hint: "real Python" },
];

/**
 * The three environments of one topic, side by side, on every page of that topic. Environments a
 * topic does not have yet are omitted rather than shown disabled.
 */
export function TopicNav({ topic, current }: { topic: string; current: Environment }) {
  const t = topicBySlug(topic);
  const items = ENVS.flatMap((e) => {
    const href = e.env === "learn" ? t.learn : e.env === "playground" ? t.playground : t.codeLab;
    return href ? [{ ...e, href }] : [];
  });
  return (
    <nav aria-label={`${t.title}: learn, experiment, execute`} className="mt-3 flex flex-wrap items-center gap-x-4 gap-y-2 border-b border-line">
      <span className="hidden text-[13px] font-medium text-fg-2 sm:inline">{t.title}</span>
      <ul className="-mb-px flex gap-1 text-[13.5px]">
        {items.map((e) => {
          const active = e.env === current;
          return (
            <li key={e.env}>
              <Link
                href={e.href}
                aria-current={active ? "page" : undefined}
                className={`flex items-baseline gap-1.5 border-b-2 px-2.5 pb-2 pt-1 ${active ? "border-accent font-medium text-fg" : "border-transparent text-fg-2 hover:border-line-strong hover:text-fg"}`}
              >
                {e.label}
                <span className="hidden text-[11.5px] font-normal text-fg-3 md:inline">{e.hint}</span>
              </Link>
            </li>
          );
        })}
      </ul>
    </nav>
  );
}
