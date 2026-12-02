// @vitest-environment jsdom
/** The real-data experiment hides its result until the learner runs it, and states computed numbers. */
import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, beforeAll, describe, expect, it } from "vitest";
import { RealDataSection } from "./RealData";

beforeAll(() => {
  window.matchMedia = ((q: string) => ({ matches: false, media: q, addEventListener() {}, removeEventListener() {} })) as unknown as typeof window.matchMedia;
  globalThis.ResizeObserver = class {
    constructor(private cb: ResizeObserverCallback) {}
    observe() {
      this.cb([{ contentRect: { width: 480 } } as ResizeObserverEntry], this as unknown as ResizeObserver);
    }
    unobserve() {}
    disconnect() {}
  } as unknown as typeof ResizeObserver;
});
afterEach(cleanup);

describe("diabetes centering experiment", () => {
  it("shows the comparison only after Run, then reveals the computed outcome", () => {
    render(<RealDataSection />);
    expect(screen.queryByRole("img", { name: /Relative excess loss/ })).toBeNull();
    fireEvent.click(screen.getByRole("button", { name: "only the centered one" }));
    fireEvent.click(screen.getByRole("button", { name: /Run both for 300 epochs/ }));
    expect(screen.getByRole("img", { name: /Relative excess loss/ })).toBeTruthy();
    expect(screen.getByText(/Centered: reached after \d+ epochs/)).toBeTruthy();
  });
});
