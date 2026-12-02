# Authoring guide

How to add a topic, a diagram, a dataset or an experiment without breaking the site's two rules: **every number shown is computed** (never typed in or invented), and **every page says where it was computed** (browser, Python, recorded, conceptual).

## 1. A new topic

1. **Maths first.** Pure functions in `web/src/lib/ml/<topic>.ts`, with tests that check them against an independent reference (NumPy/scikit-learn fixtures exported by a script in `api/scripts/`, finite differences, closed forms, invariants). Include edge cases: degenerate inputs, boundaries of stability conditions, overflow.
2. **Components** in `web/src/labs/<topic>/`: plots, explorers, the lesson's widgets and diagrams. Keep maths out of components.
3. **Routes**: `app/learn/<module>/<topic>/page.tsx` (lesson, server component), `app/labs/<topic>/page.tsx` (playground), optionally `app/code-lab/<topic>/page.tsx`.
4. **Register** the topic in `TOPICS` in `web/src/content/curriculum.ts` (links, sections, playground sections, frameworks) and mark it published in `PLANNED`. That adds the Learn | Playground | Code Lab tabs (`TopicNav`), the catalogues and search entries. Nothing else needs editing.

A topic may launch without a Playground or a Code Lab; `TopicNav` then omits that tab. Do not publish placeholder pages.

## 2. Lesson structure

Use `LessonLayout` and these sections where they apply. Adapt them to the topic; do not force every algorithm into all ten.

| Section | Answers | Typical content |
|---|---|---|
| Problem and data | What is predicted or found, from what? What is one sample? | 2–4 sentences, task type, shapes, a `DatasetCard` |
| Model and specification | What is the function? What is learned, chosen, computed? | Equations, `SpecTable` (roles: data, param, hyper, computed, grad) |
| Objective | What is minimized, and why that? | Loss, assumptions that justify it, derivations in `Expand` |
| Training | How is it minimized? | Steps, a sketch diagram, samples vs batches vs iterations vs epochs where relevant |
| Numerical example | Can I follow it by hand? | 3–5 numbers, computed by the library code, tested in exact fractions |
| Interactive example | What does the central mechanism do? | **One** compact `Figure`; full experiments stay in the playground (`TryIt` links there) |
| Assumptions and failure cases | When does it break, and what to use instead? | Mechanisms, not slogans; real data where it helps |
| Implementation | Where is the code? | A table of Code Lab versions; no full listings |
| Exercises | Did I understand? | 3–4 with expandable solutions |

Writing: define every symbol at first use, give shapes, keep paragraphs short, put proofs in `Expand`. Every numeric claim in prose is either computed at render time (e.g. `irisResult()` in the K-Means lesson) or backed by a test.

## 3. Conceptual diagrams

`web/src/components/diagram/Sketch.tsx`, geometry in `web/src/lib/sketch/rough.ts`. No external dependency (Rough.js and Excalidraw exports were considered; a 150-line deterministic module was enough and keeps diagrams typed, themeable and testable).

- Compose `SketchFigure` (viewBox, accessible title and description, legend) with `SketchBox`, `SketchEllipse`, `SketchDiamond`, `SketchArrow` and `SketchLabel`. Labels are HTML inside `foreignObject`, so KaTeX works.
- Every element needs a unique `id`: it seeds the hand-drawn jitter, so a diagram renders identically on every render and update.
- **Semantic tones** (CSS `--sem-*`, light and dark): `data` grey (observed, fixed), `param` blue (estimated parameters), `op` teal (operations, computed values), `hyper` orange (hyperparameters, controls), `grad` purple (gradients; always `dashed`). Forward flow is solid, backward flow dashed. Colour is never the only cue: label every node.
- Dynamic diagrams take the configuration as props (e.g. `LloydCycleDiagram({ n, d, k })`) and write real sizes into the shapes.
- Check every arrow against the implementation before publishing: direction, inputs, shared versus separate parameters, what is computed versus learned.
- Below `minWidth` (default 560 px) the figure scrolls horizontally instead of shrinking its labels.
- Diagrams are for concepts. **Never** sketch numerical plots: data, loss surfaces, trajectories and decision boundaries use `components/plot` (`Chart`, `SeriesPlot`) or `components/plot3d`.

## 4. Datasets

Describe every dataset with a `DatasetSpec` (`web/src/lib/data/spec.ts`) and show it with `DatasetCard`: task, what one sample is, shapes, variables, provenance, preprocessing, split, preview rows and statistics.

**Synthetic.** The generator lives in `lib/ml`; its spec in `lib/data/synthetic.ts` transcribes the generating process (TeX) and seed. Keep the two in sync.

**Real.** Only small subsets that support an existing experiment.
1. Export with a script in `api/scripts/` (see `export_datasets.py`): raw values, source, URL, licence, the exporting library version, a SHA-256 of the canonical JSON of the arrays (whole numbers serialized as integers so Python and JavaScript agree) and reference statistics computed with NumPy or scikit-learn.
2. Add a loader in `lib/data/real.ts` returning the arrays and a `DatasetSpec`.
3. Test the checksum, and that the browser maths agrees with the reference statistics.
4. Never substitute data silently. If a dataset is missing, say so on the page.

**Splits and preprocessing.** Whenever a metric is meant to estimate performance on new data, split first and fit every preprocessing step on the training rows only:
1. Use `prepareSplit` (`lib/data/split.ts`): seeded, stratified, scaler fitted on train and applied to test. In Python templates use `train_test_split(..., stratify=y, random_state=seed)` and fit scalers on `X_train`.
2. State the protocol in the spec's `split` field (sizes, seed, what the metrics are computed on), and test it: disjoint and complete indices, class proportions, and that changing test rows changes nothing about training (`split.test.ts`).
3. If a page lets the learner tune something (a threshold, λ) on the test rows, say that this spends the test set.

Larger datasets (MNIST and up) must not be committed. Plan for lazy download into a cache directory with a checksum, a clear "not downloaded" state in the UI, and small deterministic subsets for interactive use.

**User uploads** are not supported yet. Add them per topic, once that topic validates schema, size, missing values and task compatibility. Never execute uploaded content.

## 5. Playground experiments

Each experiment answers one question ("Does centering matter here?"). It has a dataset, the minimum set of controls, the actual computation, a plot and a short interpretation computed from the result. Conventions:

- Put the controls that matter first and the rest under `Expand` or "Run settings". Provide reset and seeds.
- Use `PredictPrompt` when a prediction helps. The answer is computed by the caller, and the result stays hidden until the learner runs the experiment (see `RealData.tsx`).
- For comparisons, use the same data and start, and vary only the variable under study (or give each variant its own optimal setting and say so).
- Animations step through computed states only. Tweens between two states are labelled visuals, never iterations (`lib/anim`).

## 6. Code Lab experiments

1. Write a runnable template in `api/app/experiments/templates/`. Parameters go on `name = <number>` lines; computational lines get `# @step <id>` markers.
2. Register an `Experiment` in `api/app/experiments/__init__.py`: params with ranges, step titles and summaries, watch expressions (script variables → canonical state), and notes on what is library code versus our own.
3. Test every traced step against an independent recomputation (`api/tests/`).
4. In `web/src/codelab/<topic>/`, add a state type, an inspector and a page built on `useCodeLab` and `shell.tsx`. Mark the panel that holds the current step's quantities with `emphasis`. Make secondary panels `collapsible`. Show `ProvenanceKey` under the equations.

Shared checks: `Check` (scalar) and `ArrayCheck` (whole array) in `codelab/Inspector.tsx` compare a traced value with a browser recomputation and print the tolerance. When the browser cannot recompute something (e.g. an untraced large matrix), say so instead of showing a check.

Never show internals of a library call that were not traced. For future deep-learning traces, serialize shapes, norms, summaries and selected slices instead of whole tensors (the engine caps arrays at `MAX_ARRAY_LEN`).
