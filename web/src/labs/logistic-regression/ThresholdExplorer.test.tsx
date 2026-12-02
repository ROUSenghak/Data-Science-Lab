// @vitest-environment jsdom
/** The threshold explorer: moving t changes only the decisions, and every count matches a recount. */
import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, beforeAll, describe, expect, it } from "vitest";
import { confusion } from "@/lib/ml/metrics";
import { ThresholdExplorer } from "./explorers";
import { LogisticRegressionLab } from "./LogisticRegressionLab";
import { breastCancerFits } from "./realData";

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

const counts = () => Object.fromEntries(screen.getAllByRole("cell").flatMap((c) => (/^(TN|FP|FN|TP) \d+$/.test(c.textContent ?? "") ? [c.textContent!.split(" ")] : [])).map(([k, v]) => [k.toLowerCase(), Number(v)]));

describe("ThresholdExplorer", () => {
  const f = breastCancerFits()[0];

  it("shows the confusion matrix of the current threshold, recomputed when t moves", () => {
    const { container } = render(<ThresholdExplorer y={f.split.test.y} p={f.testP} classNames={["benign", "malignant"]} />);
    expect(counts()).toEqual(confusion(f.split.test.y, f.testP, 0.5));
    // queried by element: jsdom cannot compute accessible names through the KaTeX label
    fireEvent.change(container.querySelector("input[type=range]")!, { target: { value: "0.2" } });
    const low = counts();
    expect(low).toEqual(confusion(f.split.test.y, f.testP, 0.2));
    expect(low.fn).toBeLessThanOrEqual(confusion(f.split.test.y, f.testP, 0.5).fn); // a lower t never misses more
  });

  it("switches between the ROC curve and the reliability diagram", () => {
    render(<ThresholdExplorer y={f.split.test.y} p={f.testP} classNames={["benign", "malignant"]} />);
    expect(screen.getByRole("img", { name: /ROC curve/ })).toBeTruthy();
    fireEvent.click(screen.getByRole("radio", { name: "calibration" }));
    expect(screen.getByRole("img", { name: /Reliability diagram/ })).toBeTruthy();
  });
});

describe("LogisticRegressionLab", () => {
  it("labels real and synthetic data, and reports the separable 30-feature fit", () => {
    render(<LogisticRegressionLab />);
    expect(screen.getAllByText("real observations").length).toBeGreaterThan(0);
    expect(screen.getAllByText(/synthetic data/i).length).toBeGreaterThan(0);
    expect(screen.getByText(/can be split perfectly by a hyperplane/)).toBeTruthy();
  });
});
