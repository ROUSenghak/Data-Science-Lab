import Link from "next/link";
import { TOPICS, type Environment } from "@/content/curriculum";

const linkCls = "text-accent underline-offset-2 hover:underline";

/**
 * Published topics with their three environments. Every catalogue page (Learn, Playground,
 * Code Lab) uses this list; `emphasis` puts that page's environment first.
 */
export function TopicCatalogue({ emphasis }: { emphasis: Environment }) {
  return (
    <ul className="divide-y divide-line border-y border-line">
      {TOPICS.map((t) => {
        const main = emphasis === "learn" ? t.learn : emphasis === "playground" ? t.playground : t.codeLab;
        return (
          <li key={t.slug} className="grid gap-1 py-4 sm:grid-cols-[minmax(0,1fr)_auto] sm:items-baseline sm:gap-6">
            <div className="min-w-0">
              {main ? (
                <Link href={main} className="font-serif text-lg font-semibold hover:text-accent">
                  {t.title}
                </Link>
              ) : (
                <span className="font-serif text-lg font-semibold">{t.title}</span>
              )}
              <p className="text-[14px] text-fg-3">{t.summary}</p>
            </div>
            <div className="flex flex-wrap gap-x-4 gap-y-1 text-[13.5px]">
              <Link href={t.learn} className={linkCls}>
                Lesson
              </Link>
              {t.playground && (
                <Link href={t.playground} className={linkCls}>
                  Playground
                </Link>
              )}
              {t.codeLab && (
                <Link href={t.codeLab} className={linkCls} title={(t.frameworks ?? []).join(", ")}>
                  Code Lab <span className="text-fg-3">({(t.frameworks ?? []).join(", ")})</span>
                </Link>
              )}
            </div>
          </li>
        );
      })}
    </ul>
  );
}
