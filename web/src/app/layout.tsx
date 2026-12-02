import type { Metadata } from "next";
import { Caveat, Inter, JetBrains_Mono, Source_Serif_4 } from "next/font/google";
import "katex/dist/katex.min.css";
import "./globals.css";
import { SiteHeader } from "@/components/layout/SiteHeader";
import { themeInitScript } from "@/components/layout/ThemeToggle";

const inter = Inter({ variable: "--font-inter", subsets: ["latin"] });
const serif = Source_Serif_4({ variable: "--font-source-serif", subsets: ["latin"] });
const mono = JetBrains_Mono({ variable: "--font-jetbrains", subsets: ["latin"] });
/** Handwritten annotations in conceptual diagrams only (never in plots or body text). */
const hand = Caveat({ variable: "--font-caveat", subsets: ["latin"], weight: ["500"] });

export const metadata: Metadata = {
  title: { default: "Data Science Lab", template: "%s · Data Science Lab" },
  description: "Learn machine learning through derivations, browser experiments and real, inspectable Python.",
};

export default function RootLayout({ children }: LayoutProps<"/">) {
  return (
    <html lang="en" suppressHydrationWarning className={`${inter.variable} ${serif.variable} ${mono.variable} ${hand.variable} antialiased`}>
      <head>
        <script dangerouslySetInnerHTML={{ __html: themeInitScript }} />
      </head>
      <body className="flex min-h-screen flex-col">
        <a href="#main" className="sr-only focus:not-sr-only focus:absolute focus:left-2 focus:top-2 focus:z-50 focus:rounded focus:bg-surface focus:px-3 focus:py-2">
          Skip to content
        </a>
        <SiteHeader />
        <main id="main" className="flex-1">
          {children}
        </main>
        <footer className="border-t border-line py-6 text-center text-xs text-fg-3">
          Playground figures run a TypeScript implementation in your browser, tested against NumPy. The Code Lab executes real Python. Synthetic datasets are labelled as such.
        </footer>
      </body>
    </html>
  );
}
