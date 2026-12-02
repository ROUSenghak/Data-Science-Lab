"use client";

import { useMemo, useState } from "react";
import { PredictPrompt } from "@/components/anim/PredictPrompt";
import { DatasetCard } from "@/components/data/DatasetCard";
import { Button } from "@/components/ui/controls";
import { Tex } from "@/components/math/Tex";
import { SeriesPlot } from "@/components/plot/SeriesPlot";
import { diabetesBMI } from "@/lib/data/real";
import { fmt } from "@/lib/format";
import { centeringExperiment } from "@/lib/ml/centering";
import { leastSquares, mean } from "@/lib/ml/linreg";
import { ResidualPlot } from "./explorers";
import { DataFitPlot } from "./plots";

const EPOCHS = 300;
const SUP: Record<string, string> = { "-": "⁻", "0": "⁰", "1": "¹", "2": "²", "3": "³", "4": "⁴", "5": "⁵", "6": "⁶", "7": "⁷", "8": "⁸", "9": "⁹" };
/** Log-axis tick as a power of ten, e.g. 10⁻⁶. */
const pow10 = (v: number) => {
  const e = Math.round(Math.log10(v));
  return e === 0 ? "1" : `10${String(e).replace(/./g, (c) => SUP[c] ?? c)}`;
};
const TOL = 1e-6;

/**
 * Real observations: disease progression vs BMI (442 patients). Shows the fit and residuals, then a
 * controlled experiment on the same data: gradient descent on the raw vs the centered feature.
 */
export function RealDataSection() {
  const { data, spec } = useMemo(() => diabetesBMI(), []);
  const [ran, setRan] = useState(false);
  const ls = useMemo(() => leastSquares(data), [data]);
  const runs = useMemo(() => centeringExperiment(data, EPOCHS, TOL), [data]);
  const [raw, cen] = runs;
  const r2 = 1 - ls.loss / mean(data.y.map((v) => (v - mean(data.y)) ** 2));
  // residual spread in the lower and upper half of BMI (split at the median)
  const spread = useMemo(() => {
    const med = [...data.x].sort((a, b) => a - b)[Math.floor(data.x.length / 2)];
    const sd = (keep: (x: number) => boolean) => {
      const r = data.x.flatMap((x, i) => (keep(x) ? [data.y[i] - (ls.w * x + ls.b)] : []));
      const m = mean(r);
      return Math.sqrt(mean(r.map((v) => (v - m) ** 2)));
    };
    return { med, lo: sd((x) => x < med), hi: sd((x) => x >= med) };
  }, [data, ls]);
  const series = runs.map((r, k) => ({
    label: `${r.label} x (κ = ${fmt(r.condition, r.label === "raw" ? 0 : 1)}, η = ${fmt(r.lr, 4)})`,
    color: k === 0 ? "var(--viz-residual)" : "var(--viz-model)",
    points: r.relExcess.map((v, t) => [t, v > 1e-15 ? v : null] as [number, number | null]),
  }));

  return (
    <div className="space-y-6">
      <DatasetCard spec={spec} columns={["bmi (kg/m²)", "progression"]} rows={data.x.map((x, i) => [x, data.y[i]])} />

      <div className="grid gap-4 lg:grid-cols-2">
        <div className="min-w-0">
          <DataFitPlot data={data} lines={[{ w: ls.w, b: ls.b, label: `least squares: ŷ = ${fmt(ls.w, 2)}x ${ls.b < 0 ? "−" : "+"} ${fmt(Math.abs(ls.b), 1)}`, color: "var(--viz-model)" }]} height={280} axes={{ x: "BMI (kg/m²)", y: "progression one year later", includeOrigin: false }} />
        </div>
        <div className="min-w-0">
          <ResidualPlot data={data} height={280} xLabel="BMI (kg/m²)" includeOrigin={false} />
        </div>
      </div>
      <p className="max-w-3xl text-[14.5px] text-fg-2">
        The line explains <Tex>{`R^2 = ${fmt(r2, 2)}`}</Tex> of the variance: BMI is associated with progression, but most of the variation comes from elsewhere. The residuals scatter around zero without an obvious curve, but their standard deviation is {fmt(spread.lo, 0)} below the median BMI ({fmt(spread.med, 1)}) and {fmt(spread.hi, 0)} above it: the noise is not constant, which matters for confidence intervals, not for the fit itself. Note the intercept: <Tex>{`b^* = ${fmt(ls.b, 1)}`}</Tex> is the prediction at BMI = 0, far outside the data, and has no meaning of its own.
      </p>

      <div>
        <h3 className="mb-1 font-serif text-lg font-semibold">Does centering matter here?</h3>
        <p className="mb-3 max-w-3xl text-[14.5px] text-fg-2">
          Two gradient-descent runs on these 442 patients, both starting from the line <Tex>{"\\hat y = 0"}</Tex>. One uses BMI as recorded (mean {fmt(mean(data.x), 1)}), the other <Tex>{"x - \\bar x"}</Tex>. Each uses its own best fixed learning rate <Tex>{"\\eta = 2/(\\lambda_{\\min}+\\lambda_{\\max})"}</Tex>, so only the geometry differs.
        </p>
        <PredictPrompt
          question={<>After {EPOCHS} epochs, which run is within a factor 10⁻⁶ of the minimum loss?</>}
          options={[
            { value: "both", label: "both" },
            { value: "centered", label: "only the centered one" },
            { value: "raw", label: "only the raw one" },
          ]}
          answer={raw.epochsToTol != null && cen.epochsToTol != null ? "both" : cen.epochsToTol != null ? "centered" : "raw"}
          revealed={ran}
          resetKey="diabetes"
          explanation={
            <>
              Centered: {cen.epochsToTol != null ? `reached after ${cen.epochsToTol} epochs` : "not reached"}. Raw: {raw.epochsToTol != null ? `reached after ${raw.epochsToTol} epochs` : `not reached; the excess loss is still ${fmt(raw.relExcess[EPOCHS], 2)} · L*`}. The slow error component shrinks by a factor <Tex>{"(\\kappa-1)/(\\kappa+1)"}</Tex> per epoch: {fmt(cen.rate, 3)} centered, {fmt(raw.rate, 5)} raw.
            </>
          }
        />
        <div className="mt-3">
          {ran ? (
            <SeriesPlot series={series} xLabel="epoch" yLabel="(L − L*) / L*" log height={260} ariaLabel="Relative excess loss per epoch, raw versus centered feature" digits={3} yFormat={pow10} />
          ) : (
            <Button variant="primary" onClick={() => setRan(true)}>
              Run both for {EPOCHS} epochs
            </Button>
          )}
        </div>
        {ran && (
          <p className="mt-2 max-w-3xl text-[13px] text-fg-3">
            Exact full-batch gradient descent, computed in your browser. The excess loss is evaluated as <Tex>{"\\tfrac12 (\\boldsymbol\\theta-\\boldsymbol\\theta^*)^\\top H (\\boldsymbol\\theta-\\boldsymbol\\theta^*)"}</Tex>, which is exact for this quadratic loss. With <Tex>{"\\eta = 2/(\\lambda_{\\min}+\\lambda_{\\max})"}</Tex> both error components shrink by the same factor <Tex>{"(\\kappa-1)/(\\kappa+1)"}</Tex> per epoch, so the raw run hardly moves. A smaller η would remove the steep component faster but make the flat one even slower. Values below 10⁻¹⁵ are not drawn.
          </p>
        )}
      </div>
    </div>
  );
}
