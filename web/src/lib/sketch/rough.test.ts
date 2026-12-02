import { describe, expect, it } from "vitest";
import { seedOf, sketchArrow, sketchEllipse, sketchRect } from "./rough";

describe("sketch geometry", () => {
  it("is deterministic: the same id gives the same strokes on every render", () => {
    expect(sketchRect(10, 20, 100, 50, "box")).toBe(sketchRect(10, 20, 100, 50, "box"));
    expect(sketchEllipse(0, 0, 40, 20, "e")).toBe(sketchEllipse(0, 0, 40, 20, "e"));
    expect(sketchArrow([{ x: 0, y: 0 }, { x: 50, y: 0 }], "a")).toEqual(sketchArrow([{ x: 0, y: 0 }, { x: 50, y: 0 }], "a"));
  });

  it("differs between ids", () => {
    expect(seedOf("a")).not.toBe(seedOf("b"));
    expect(sketchRect(10, 20, 100, 50, "a")).not.toBe(sketchRect(10, 20, 100, 50, "b"));
  });

  it("stays close to the exact geometry (restrained roughness)", () => {
    const nums = sketchRect(10, 20, 100, 50, "box").match(/-?\d+(\.\d+)?/g)!.map(Number);
    const xs = nums.filter((_, i) => i % 2 === 0);
    const ys = nums.filter((_, i) => i % 2 === 1);
    expect(Math.min(...xs)).toBeGreaterThan(10 - 4);
    expect(Math.max(...xs)).toBeLessThan(110 + 4);
    expect(Math.min(...ys)).toBeGreaterThan(20 - 4);
    expect(Math.max(...ys)).toBeLessThan(70 + 4);
  });

  it("puts the arrow head at the end point, pointing back along the shaft", () => {
    const { head, end } = sketchArrow([{ x: 0, y: 0 }, { x: 100, y: 0 }], "h");
    expect(end).toEqual({ x: 100, y: 0 });
    const pts = head.match(/-?\d+(\.\d+)?/g)!.map(Number);
    expect(pts[0]).toBe(100);
    expect(pts[2]).toBeLessThan(100); // wings trail behind the tip
    expect(pts[6]).toBeLessThan(100);
  });
});
