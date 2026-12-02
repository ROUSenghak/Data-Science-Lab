// @vitest-environment jsdom
/** Loading the real Iris data in the K-Means playground: the dataset card describes real observations and K follows. */
import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, beforeAll, describe, expect, it } from "vitest";
import { KMeansLab } from "./KMeansLab";

beforeAll(() => {
  window.matchMedia = ((q: string) => ({ matches: q.includes("reduce"), media: q, addEventListener() {}, removeEventListener() {} })) as unknown as typeof window.matchMedia;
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

describe("K-Means playground datasets", () => {
  it("starts on synthetic data, labelled as such", () => {
    render(<KMeansLab />);
    expect(screen.getAllByText(/synthetic data/i).length).toBeGreaterThan(0);
  });

  it("loads Iris (petal) as real observations with its source, and hides the generator controls", () => {
    render(<KMeansLab />);
    fireEvent.change(screen.getByLabelText("Dataset"), { target: { value: "iris-petal" } });
    expect(screen.getByText("real observations")).toBeTruthy();
    expect(screen.getAllByText(/Fisher/).length).toBeGreaterThan(0);
    expect(screen.queryByText("points n")).toBeNull();
    expect(screen.getByText(/About this dataset: .*petal length × petal width, n = 150/)).toBeTruthy();
  });
});
