import type { NextConfig } from "next";

/** Python execution service (FastAPI). Override with PY_API_URL. */
const PY_API_URL = process.env.PY_API_URL ?? "http://127.0.0.1:8000";

const nextConfig: NextConfig = {
  cacheComponents: true,
  partialPrefetching: true,
  turbopack: {
    root: process.cwd(),
    rules: {
      "*.css": {
        loaders: ["@tailwindcss/turbopack"],
        as: "*.css",
      },
    },
  },
  async redirects() {
    return [
      // The linear-regression Code Lab used to live at /code-lab?framework=…; the query is forwarded.
      { source: "/code-lab", has: [{ type: "query", key: "framework" }], destination: "/code-lab/linear-regression", permanent: false },
      // Projects are hidden until real projects exist.
      { source: "/projects", destination: "/learn", permanent: false },
    ];
  },
  async rewrites() {
    return [{ source: "/api/py/:path*", destination: `${PY_API_URL}/:path*` }];
  },
};

export default nextConfig;
