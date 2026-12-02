/* Shared by the server-rendered lesson and the client graph, so it lives outside any "use client" module. */
/** The lesson's 2-2-1 network and samples. */
export const TINY = {
  params: { w: [[0.5, -1.2], [0.8, 0.3]] as [[number, number], [number, number]], b: [0.1, -0.2] as [number, number], v: [1.5, -0.7] as [number, number], c: 0.05 },
  samples: [
    { x: [0.9, -0.4] as [number, number], y: 1 },
    { x: [-1.0, 0.6] as [number, number], y: 0 },
    { x: [0.2, 1.1] as [number, number], y: 1 },
  ],
};

