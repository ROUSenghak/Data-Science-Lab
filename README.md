# Data Science Lab

An interactive platform for learning data science: the mathematics, an in-browser playground, and real Python you can step through.

**Read the math → explore the code → execute it → watch the model learn → inspect each intermediate value.**

Four complete vertical slices: **linear regression**, **logistic regression**, **K-Means clustering** and **MLP and backpropagation**.

Each topic has three environments, linked to each other by a tab bar on every page of the topic:

| Topic | Learn | Playground (browser, TypeScript) | Code Lab (real Python) |
|---|---|---|---|
| Linear regression | `/learn/machine-learning/linear-regression` | `/labs/linear-regression` | `/code-lab/linear-regression?framework=numpy\|pytorch\|sklearn` |
| Logistic regression | `/learn/machine-learning/logistic-regression` | `/labs/logistic-regression` | `/code-lab/logistic-regression?framework=numpy\|pytorch\|sklearn` |
| MLP and backpropagation | `/learn/deep-learning/mlp` | `/labs/mlp` | `/code-lab/mlp?framework=numpy\|pytorch` |
| K-Means | `/learn/machine-learning/k-means` | `/labs/k-means` | `/code-lab/k-means?framework=numpy\|sklearn` |

Catalogues: `/learn` (topics, plus the planned curriculum in one collapsed list), `/labs`, `/code-lab`. Only published topics appear in navigation and search; the planned curriculum lives in `web/src/content/curriculum.ts` (`PLANNED`). Old links redirect: `/code-lab?framework=…` → `/code-lab/linear-regression?framework=…`, `/projects` → `/learn`.

## Run it

Requirements: Node ≥ 20.9 and Python 3.12. NumPy, scikit-learn and PyTorch can come from the system Python, because the venv uses `--system-site-packages`.

```bash
make setup   # venv + pip install, npm install
make dev     # API on :8000 and web on :3000 (or run `make api` and `make web` in two terminals)
make test    # pytest + vitest + tsc + eslint
```

Open http://localhost:3000. The web app proxies `/api/py/*` to the Python service (`PY_API_URL`, default `http://127.0.0.1:8000`). If the service is down, the Code Lab says so and shows no results.

## Architecture

```
api/                         Python execution service (FastAPI)
  app/engine.py              template parsing, parameter substitution, line tracer, serialization
  app/experiments/__init__.py  experiment registry: params, steps, watch expressions, honesty notes
  app/experiments/templates/   runnable scripts: linreg_{numpy,pytorch,sklearn}.py, logreg_{numpy,pytorch,sklearn}.py, mlp_{numpy,pytorch}.py, kmeans_{numpy,sklearn}.py
  app/main.py                GET /experiments, GET /experiments/{id}, POST /experiments/{id}/run
  tests/                     numerical correctness tests (test_linear_regression.py, test_kmeans.py)
  scripts/export_fixtures.py writes a real NumPy trajectory for the TypeScript tests
  scripts/export_datasets.py exports the bundled real datasets from scikit-learn's copies (deterministic; checksummed)
docs/
  AUTHORING.md               how to add a lesson, a diagram, a dataset, a playground experiment or a Code Lab
  ROADMAP.md                 prioritized plan for the next topics (logistic regression → generative models)
web/src/
  content/curriculum.ts      published TOPICS (lesson/playground/Code Lab links, sections), PLANNED curriculum, search index
  components/layout/         TopicNav (Learn | Playground | Code Lab tabs), TopicCatalogue, header, search, theme
  components/ui/lesson.tsx   LessonLayout, Figure, SpecTable (role of every quantity), TryIt, Exercise
  components/diagram/        hand-drawn conceptual diagrams (SketchFigure, SketchBox, SketchArrow, …), semantic colours
  lib/sketch/rough.ts        deterministic sketch geometry, seeded by element id (no dependency)
  lib/data/                  DatasetSpec (provenance, shapes, variables, split), summaries, real-data loaders, synthetic specs
  lib/data/split.ts          seeded stratified train/test split and a scaler fitted on training rows only (ported to Python for cross-checks)
  data/real/*.json           small real datasets (diabetes BMI, Iris, Breast Cancer Wisconsin) with source, licence, SHA-256 and NumPy/scikit-learn reference values
  components/data/           DatasetCard: compact spec table + sample preview + statistics
  lib/ml/                    pure TypeScript math (linreg, kmeans, seeded RNG) and its tests
  lib/ml/gdTimeline.ts       gradient descent as displayable frames, convergence regime, eigen-direction errors, run summaries
  lib/ml/lossLandscape.ts    loss-surface geometry shared by the 2D and 3D views: window, contour levels, exact grid, clipping
  lib/anim/                  pure animation logic: playback reducer, tween rules, focus keys (equation ↔ plot)
  components/anim/           usePlayback, useTween, useReducedMotion, PlaybackBar, FocusProvider/LinkedMath, PredictPrompt
  components/plot3d/         reusable 3D plot (three.js + React Three Fiber): axes, labels, camera, primitives, WebGL fallback
  components/                layout (header, search, theme), math (KaTeX), plot (SVG Chart), code (CodeView), ui
  labs/linear-regression/    plots, gradient-descent explorer, two-run comparison, 2D/3D loss landscape, real-data section, pipeline diagram, playground, lesson widgets
  lib/ml/logreg.ts           logistic regression: stable sigmoid and cross-entropy, gradient, GD, Newton (reference optimum), exact probability bands
  lib/ml/metrics.ts          confusion matrix, rates, ROC/AUC (ties handled), calibration bins, Brier score, log-loss from logits
  lib/ml/classification.ts   seeded two-class generators: Gaussian classes (with the Bayes-optimal model), separable, XOR
  labs/logistic-regression/  class plot with exact probability bands, sigmoid explorer, CE-vs-MSE gradient, boundary GD explorer, threshold/ROC/calibration explorer, failure cases, pipeline diagram
  lib/ml/mlp.ts              one-hidden-layer MLP: forward, hand-written backprop, GD with snapshots, dead units, grid evaluation
  lib/ml/autograd.ts         scalar reverse-mode autograd (for the node-by-node backprop view)
  labs/mlp/                  probability map, hidden-unit maps, backprop graph stepper, training explorer, init and dead-ReLU experiments, layer diagram
  labs/k-means/              cluster plot (Voronoi cells), objective plot, Lloyd stepper (2D and 3D), init comparison, elbow, Lloyd-cycle diagram, lesson widgets
  codelab/                   API client, wire types, snapshot folding, linear-regression Inspector and CodeLab
  codelab/useCodeLab.ts      lab-independent state: load, run, replay, keyboard (shared by every Code Lab page)
  codelab/shell.tsx          lab-independent UI: toolbar, code panel, output, variables, callouts
  codelab/kmeans/            K-Means trace helpers, inspector and page component
  codelab/logreg/            logistic-regression trace helpers, inspector and page component
  codelab/mlp/               MLP inspector (browser recomputation of every layer from traced parameters) and page component
  app/                       routes (Next.js App Router)
```

### How the Code Lab stays truthful

1. **There is no arbitrary code execution.** The client picks an experiment id and sends numbers. Each parameter is type-checked and range-checked (`Param.coerce`), then substituted into its `name = value` line. The executed source is exactly what the editor displays, and line numbers never change.
2. **Steps are traced, not animated.** Templates mark computational lines with trailing `# @step <id>` comments, which are stripped before execution. `sys.settrace`, restricted to the template's own frame, records a snapshot after each marked group executes. Each snapshot holds:
   - the line range that produced it, which is what the editor highlights;
   - *watch expressions* that map the script's variables to a canonical state (`w`, `b`, `y_hat`, `loss`, `dw`, `db`, …), which drives the plots and the inspector;
   - a debugger-style view of the namespace.

   Snapshots are diff-encoded; `codelab/fold.ts` rebuilds the full states.
3. **Library internals are not invented.** PyTorch gradients come from `loss.backward()` and are read from `.grad`; updates come from `torch.optim.SGD`. For scikit-learn, `.fit()` is a single untraced call, and the page says so. Only what the estimator exposes is shown (`coef_`, `intercept_`, and the `lstsq` outputs `rank_`, `singular_`), with a separate normal-equations solve as an independent check.
6. **Loss and parameters always match.** Inside the loop, `loss` is computed before each update, so the GD templates end with an `evaluate` step that computes L(θ_T) for the returned parameters. The training history plots θ_t, L(θ_t) and ∇L(θ_t) of the same epoch t; the final evaluation is epoch T.
4. **Browser checks are labelled.** The inspector substitutes traced Python values into each equation. Each "✓" line is a separate browser recomputation, compared at float64 tolerance (1e-9), or 1e-4 for PyTorch's float32.
5. **Reproducible.** Every template seeds `np.random.default_rng(seed)`, and PyTorch also calls `torch.manual_seed`. The same seed gives the same data in all three implementations, which is tested.

### Playground vs Code Lab

The Playground and the lesson widgets run a TypeScript implementation in the browser so they respond instantly. They are labelled "Runs in browser (TypeScript)". `web/src/lib/ml/linreg.test.ts` checks that implementation against a trajectory produced by the real NumPy experiment (to 1e-10) and against scikit-learn's closed-form solution.

Loss-surface contours are exact. The MSE is quadratic, so its level sets are ellipses computed from the Hessian's eigendecomposition; nothing is sampled or interpolated.

### Logistic regression specifics

- **One convention everywhere** (NumPy template, TypeScript, tests): positive class y = 1; predict positive iff p ≥ t; loss = mean of softplus(z) − y·z (never log of a rounded probability) + (λ/2)‖w‖², intercept not penalized; scikit-learn's C maps to λ = 1/(C·n).
- **Leakage-free evaluation.** Every real-data metric comes from a stratified, seeded train/test split; the scaler is fitted on the training rows only. The browser split (`lib/data/split.ts`) is ported to Python (`export_datasets.py`), and a test checks that both choose the same 113 test rows of Breast Cancer Wisconsin. The Code Lab uses scikit-learn's `train_test_split(stratify=y)`.
- **Reference optimum.** `newton()` (IRLS with backtracking, pure Newton steps once ‖∇L‖ < 1e-6) gives L*; on the real data it matches scikit-learn (run at tol 1e-12) to 1e-6. Its `converged` flag means ‖∇L‖ < tol: on separable data without a penalty there is no minimizer, so tests check that scaling θ up still lowers the loss.
- **What scikit-learn's default solver delivers.** L-BFGS stops at a gradient of 1e-4. Measured against the exact Newton optimum: coefficients agree to ~1e-3 with 2 features and ~2e-2 with 30 correlated features; the loss to ~1e-8 and ~3e-6. The Code Lab reports this instead of claiming equality.
- **Real data finding used in the lesson.** With all 30 features the 456 training tumours are linearly separable; without a penalty ‖w‖ runs off (Newton stops at ≈ 7000) and the test log-loss is 9.74 instead of 0.038 (tested).
- **Probability bands are exact.** z is linear in x, so each band of p is a strip between two parallel lines, clipped to the plot (no raster).
- The 30-feature training matrix (> 2000 values) is not traced in the Code Lab; coefficients, probabilities and metrics are, and the page says what the browser cannot recompute.

### MLP specifics

- **One hidden layer, written out.** `lib/ml/mlp.ts` and `mlp_numpy.py` use the same shapes (W₁ is d × H) and the same four backward products; the TypeScript backprop reproduces two NumPy runs (tanh, ReLU) to 1e-12, and PyTorch's autograd reproduces the NumPy gradients to 2e-5 (float32). Both frameworks start from the same NumPy-drawn weights.
- **Traces carry summaries, not n × H matrices.** Tracing Z₁, A₁ and dZ₁ every epoch would make a run ~10 MB. The parameters, their gradients and p are traced in full; the hidden layer is recorded as per-unit means and active fractions, and the browser recomputes the matrices from the traced parameters and checks them against those summaries.
- **The decision boundary is a grid, and says so.** An MLP's boundary is nonlinear, so the probability map is a 48 × 48 grid of exact evaluations at cell centres (no interpolation, no contour fitting).
- **Claims in the experiments are computed, then verified once by hand.** Initialization: scale 0 never moves (gradients exactly 0), 0.1 sits on a plateau, 8 starts saturated and recovers on this problem, 1 trains steadily. Dead ReLUs: on the moons data, η ≥ 10 kills several of 8 units within 50 epochs while η ≤ 6 kills none (probed before the text was written; the page states the numbers of the current run).
- The scalar autograd engine (`lib/ml/autograd.ts`) exists for the node-by-node view; it is tested against the matrix backprop.

### K-Means specifics

- **One convention everywhere** (NumPy template, TypeScript, tests): squared Euclidean distance; `argmin` ties go to the lowest index; an **empty cluster keeps its previous centroid**; stop after the first iteration in which no label changes (scikit-learn's rule with `tol=0`). scikit-learn relocates empty clusters instead; the page says so.
- **Two kinds of objective value.** In the NumPy loop, `J` is recorded after the assignment (new labels, old centroids: an intermediate state) and after the update (a completed iteration, i.e. the inertia). Plots draw them as hollow and filled points.
- **scikit-learn is not traced inside `.fit()`.** Only `cluster_centers_`, `labels_`, `inertia_`, `n_iter_` and `transform()` are shown, plus our own NumPy re-computation as a check.
- **Cluster colours** are the 8 categorical slots in fixed order (`--viz-cluster-1…8`). Beyond three slots hue alone is not separable in a scatter (validated), so every cluster also has its own marker shape, centroids carry μⱼ labels, and every plot has a data table.
- Nearest-centroid regions are exact Voronoi cells (half-plane clipping), not a sampled raster.
- `MAX_ARRAY_LEN` is 2000 so that the n × K distance matrix (n ≤ 200, K ≤ 8) can be traced.

## Animations

Every animated view follows the same rules, enforced in `lib/anim/` and tested in `lib/anim/anim.test.ts`:

1. **Playback steps through computed states.** `usePlayback` (Code Lab replays, the gradient-descent explorer, the comparison, Lloyd's algorithm) only ever points at a state that the math produced: an epoch, one of the four computations inside an epoch, a K-Means half-step, a traced Python snapshot.
2. **Tweens are labelled visuals, not iterations.** `useTween` only animates a *single* step between finite states, and always starts from the previous computed state. A gradient-descent glide follows the exact segment θₜ → θₜ − η∇L. A centroid glide shows where μⱼ jumps, and the Voronoi cells are recomputed exactly for the centroids as drawn. Jumps over several states snap. Equations and tables always show the computed state.
3. **Equations and plots share a focus.** Equation terms are marked with `hl(focus, tex)`, which KaTeX renders as `\htmlData` (the only trusted command). Hovering a term emphasises the matching residual, squared error, gradient component or cluster, and hovering the plot highlights the term.
4. **Reduced motion is respected.** With `prefers-reduced-motion`, tweens snap and CSS transitions are off.
5. **Transitions are a small requestAnimationFrame hook**, shared by the 2D and 3D views. The only dependency added is three.js / React Three Fiber, for the 3D views below.

What the gradient-descent explorer shows (`labs/linear-regression/GradientDescentExplorer.tsx`):
- per epoch, or "inside an epoch" (predict → loss → gradient → update);
- squared residuals as squares whose area ∝ rᵢ²;
- the update split into −η∂L/∂w and −η∂L/∂b on equal-scale axes, with the level set through θₜ, so −∇L is visibly perpendicular to it;
- H's steep/flat eigen-directions, and the error along each with its exact factor 1 − ηλ;
- a stability gauge (no overshoot / zigzag / diverges at 1/λmax and 2/λmax) that you can click;
- draggable θ₀;
- a prediction to make before playing.

`GDComparison` replays two learning rates in sync and plots the excess loss on a log axis.

## 3D views

3D is used in two places where it shows something the 2D view cannot: the loss surface of linear regression, and K-Means on three features. Every 2D view is kept; 3D is an alternative, never a replacement.

**Loss landscape** (`labs/linear-regression/LossLandscapeView.tsx`). The loss panel of the fit explorer, the gradient-descent explorer, the two-run comparison and the Code Lab has a *2D contours / 3D surface* switch.
- Both views receive the same props from the same parent state (data, window, trajectory, current θ, pending update, focus), so switching never changes the experiment or the playback position. In the Code Lab the 3D marker is the traced Python (w, b).
- One pure module, `lib/ml/lossLandscape.ts`, gives both views the window (`autoDomain`), the contour levels (`contourLevels`) and the surface colour (`levelShade`, the 2D view's layered fills).
- Exact values: surface nodes, contour heights, iterates, the marker and the hover read-out are `mse()` evaluations. Between nodes the surface is flat triangles; the page states the bound `interpolationErrorBound` (h²λmax/8). Segments between iterates are drawn on the surface because θ moves in a straight line in (w, b); the in-between points are not iterations.
- The box top is 30% above the starting loss (`plotTop`), and the surface and paths are cut there by a clipping plane (`clipAbove`), not squashed. Without this, the window's corner loss (≈ 300) would push the whole descent into the bottom few percent of the box.
- Linked to the equations: hovering ∂L/∂w or ∂L/∂b emphasises that component of the update on the floor; hovering L(θ), or the *loss* stage inside an epoch, emphasises the marker's height (the loss is the height).
- Clicking the surface sets θ₀, as clicking the 2D plot does.

**K-Means with three features** (`labs/k-means/KMeans3DExplorer.tsx`, lesson section *More than two features*). It uses the same Lloyd implementation (`lib/ml/kmeans.ts` is dimension-generic; the 2D results are unchanged and still match the NumPy fixtures) and the same playback. Two of the three generating groups share their (x₁, x₂) centre, so *Top view* (the projection onto x₁, x₂) shows two blobs where the algorithm finds three. All axes share one unit, so drawn distances are the distances used.

**Foundation** (`components/plot3d/`, reusable for PCA, probability surfaces and similar views later):
- `Plot3D` provides box axes with tick labels on the edges facing the camera, HTML labels projected each frame, and an orthographic camera, so the top view is exactly the 2D chart.
- Orbit only, with no panning and no automatic rotation. Elevation is limited. The wheel scrolls the page unless Ctrl/⌘ is held, and vertical touch swipes scroll the page.
- Keyboard, when the plot is focused: ← → rotate, ↑ ↓ tilt, + − zoom, T top view, 0 reset. Arrow keys do not reach the Code Lab's replay shortcuts.
- `frameloop="demand"`: nothing is drawn while the scene is static (checked: 0 draw calls when idle).
- `scene.ts` (pure, tested) holds the data→scene mapping, camera orbit, zoom fit and tick placement. `primitives.tsx` holds fat lines, instanced dots and arrows, all disposed on change. `support.ts` holds WebGL detection and theme colours.
- three.js and React Three Fiber are loaded with `next/dynamic` only when a 3D view is opened. Without WebGL, the 3D option is disabled and the 2D view (or, for K-Means, two exact projections) is shown; an error boundary does the same if WebGL fails at runtime.

## Tests

- `api/tests/test_linear_regression.py` (24 tests):
  - every traced forward pass, loss, gradient and update equals the hand-derived formula;
  - gradients match finite differences;
  - gradient descent follows the exact linear error dynamics `θ_t − θ* = (I − ηH)^t (θ_0 − θ*)`;
  - divergence above `2/λ_max` is reported, not crashed;
  - PyTorch autograd matches the analytic gradient and the NumPy trajectory;
  - scikit-learn matches the normal equations;
  - snapshot lines point at the right code;
  - invalid parameters are rejected (422), including integers too large for a float;
  - the final loss belongs to the final parameters, and the printed loss is that value;
  - manifest steps match the template's `@step` markers;
  - run limits stop execution with an error instead of crashing.
- `api/tests/test_kmeans.py` (62 tests). Guarantees: every traced distance, assignment (including the tie rule), centroid mean, cluster sum and objective equals an independent recomputation; J never increases across half-steps; the stopping rule and final evaluation; the empty-cluster policy; duplicate points with coincident centroids; k-means++ when every sampling weight is 0 (fewer distinct points than K: uniform draw instead of a division by zero); reproducible seeds; identical labels, centroids, inertia and `n_iter_` as `sklearn.cluster.KMeans` given the same initial centroids, `tol=0` and `max_iter`; consistency of the scikit-learn template's attributes; invalid parameters (422). One empirical, seed-specific test is labelled as such (restarts escaping a local minimum).
- `web/src/lib/ml/kmeans.test.ts`, `web/src/codelab/kmeans/trace.test.ts` (25 tests): the TypeScript Lloyd iteration reproduces three NumPy runs exactly (including empty clusters and a local minimum), silhouette equals scikit-learn's, J is non-increasing on 147 random cases, Voronoi cells tile the plane and contain exactly their nearest points, duplicates, invalid input, seeds.
- `web/src/lib/ml/linreg.test.ts`, `web/src/codelab/fold.test.ts` (16 tests): TypeScript math against NumPy and scikit-learn fixtures, the stability bound, ellipse level sets, PRNG determinism, snapshot folding, per-epoch history alignment and step lookup.
- `web/src/lib/ml/gdTimeline.test.ts` (13 tests). Guarantees:
  - every animation frame shows computed values, and an update frame's θₜ₊₁ is what the next forward pass uses;
  - each eigen-component of the error is multiplied by exactly 1 − ηλ per step;
  - monotone runs never flip the steep component; zigzag runs flip it every step while the loss never rises; diverging runs grow;
  - overflow is reported, not crashed;
  - the final loss belongs to the final parameters.
- `web/src/lib/anim/anim.test.ts`, `web/src/lib/format.test.ts` (13 tests):
  - the playback index always points at an existing state, and stride and replay work;
  - tweens end exactly on the computed state and never animate jumps, non-finite values or reduced motion;
  - focus keys round-trip through KaTeX's rendered `data-hl`;
  - squared numbers typeset at every magnitude (a diverging run reaches 1e26).
- `web/src/lib/ml/lossLandscape.test.ts`, `web/src/components/plot3d/scene.test.ts` (27 tests): the surface grid holds exact `mse()` values; the window maximum is at a corner; the stated mesh error bound holds; contour levels and shading match the 2D view; path clipping (window and box top) keeps exact iterates; the box top contains the start; the top view is oriented like the 2D chart; the zoom fit keeps every box corner on the canvas.
- `web/src/labs/linear-regression/LossLandscapeView.test.tsx` (jsdom, 5 tests, three.js stubbed): the 3D view receives exactly the computed frame (θₜ, path, pending update, box top); switching 2D ↔ 3D keeps the playback position; changing η recomputes the same run; the *loss* stage and hovered equation terms reach the 3D view; without WebGL the 3D option is disabled and the 2D view stays.
- `web/src/lib/ml/kmeans3d.test.ts`, `web/src/labs/k-means/KMeans3DExplorer.test.tsx` (7 tests): 3D distances use every feature; every 3D half-step equals an independent recomputation and J never increases; the 3D figure gets the computed phases and falls back to two projections without WebGL. One empirical, seed-specific test backs the lesson's claim (3 features recover the groups, the first 2 cannot).
- `web/src/lib/ml/linreg.edge.test.ts`, `centering.test.ts`, `labs/linear-regression/example.test.ts` (16 tests): a constant feature (singular normal equations: minimum-norm solution, λ_min = 0, κ = ∞, GD still reaches a minimizer); η exactly at 2/λ_max neither converges nor diverges; overflow stops the run without NaN frames; centering never increases κ and keeps the fitted line (200 random datasets); the excess-loss quadratic form; the lesson's hand-worked step in exact fractions.
- `api/tests/test_logistic_regression.py` (32 tests): every traced forward pass, loss, gradient and update equals the formula (with and without λ, both datasets); gradients match finite differences; GD reaches an independent Newton solve; the split is stratified, reproduced from the seed, and the scaler uses training rows only (training statistics differ from all-row statistics); PyTorch matches NumPy and `.grad` is the data term only; scikit-learn's objective is within its tolerance of the Newton optimum; confusion counts match the threshold; Breast Cancer has 212 malignant tumours with y = 1; invalid parameters (422).
- `web/src/lib/ml/logreg.test.ts`, `metrics.test.ts`, `lib/data/split.test.ts`, `labs/logistic-regression/*.test.ts(x)` (37 tests): GD reproduces the NumPy trajectory to 1e-12; sigmoid and cross-entropy at extreme logits; Hessian against finite differences; Newton converges and GD approaches it; large-sample fits approach the Bayes-optimal model; separable data (‖w‖ grows without λ, bounded with λ); XOR (chance for a line, > 97% with x₁x₂); AUC equals the pairwise-ranking probability (with ties); ROC points equal the confusion at their threshold; calibration bins; the accuracy paradox; split disjointness, stratification, determinism and no leakage; exact probability bands; the hand-worked step in exact fractions; the threshold explorer's counts.
- `api/tests/test_mlp.py` (17 tests): every traced hidden layer (via its summaries), output, loss, gradient and update equals an independent recomputation; gradients match finite differences for tanh and ReLU on all three datasets; PyTorch autograd reproduces the NumPy backprop over 40 epochs; zero initialization never moves and identical units stay identical; the final evaluation belongs to the trained network; same data and initial weights across frameworks; the largest run stays within the limits; invalid parameters (422).
- `web/src/lib/ml/mlp.test.ts` (10 tests): the browser backprop reproduces two NumPy runs to 1e-12; finite differences for tanh, ReLU and sigmoid; scalar autograd equals the matrix backprop; symmetry; XOR solved by 4 tanh units; a dead ReLU unit gets exactly zero gradient; snapshots hold θ_t with quantities evaluated at θ_t.
- `web/src/lib/data/real.test.ts` (12 tests): SHA-256 of the bundled real data; least squares, Hessian eigenvalues and Iris statistics agree with NumPy; best-of-10 K-Means on Iris reaches scikit-learn's inertia (rel. 1e-12); Breast Cancer: same test rows as the Python split, scaler statistics, coefficients and test probabilities equal scikit-learn's, AUC, Brier, log-loss and calibration bins equal scikit-learn's to 1e-14; separability of the 30-feature training set.
- `web/src/lib/sketch/rough.test.ts` (4 tests): sketch geometry is deterministic per id and stays within a few pixels of the exact shape.
- `web/src/labs/k-means/KMeansLab.test.tsx`, `labs/linear-regression/RealData.test.tsx` (jsdom, 3 tests): loading Iris labels the data as real with its source; the centering experiment shows its result only after the learner runs it.
- `kmeans.test.ts` also checks what the K-Means animation claims: per-cluster Jⱼ sum to J, and the points ringed "will switch" after an update are exactly those the next assignment changes.

## Adding a topic, dataset, diagram or experiment

See [docs/AUTHORING.md](docs/AUTHORING.md). In short: pure maths in `web/src/lib/`, components in `web/src/labs/<topic>/`, routes under `web/src/app/`, and one entry in `TOPICS` (`web/src/content/curriculum.ts`), which adds the topic tabs, the catalogues and search. Python experiments are registered in `api/app/experiments/__init__.py`.

## Notes

- Next.js 16 with Cache Components; all pages prerender statically. Client components that read the URL (`useSearchParams`) sit inside `<Suspense>`.
- Plot colours use the roles defined in `globals.css` (`--viz-model`, `--viz-residual`, `--viz-alt`, …), with separate light and dark values. Every chart has axis labels, a legend, hover values and a data-table view.
- The execution service serializes runs with a lock, because tracing and stdout capture are process-global. Run time is bounded by parameter ranges (epochs ≤ 200, n ≤ 100 for linear regression, n ≤ 400 for logistic regression) and by a 10 s / 5000-snapshot budget checked between template lines.

### Readiness

The site is ready for local and classroom use on a trusted machine: every page prerenders statically, the browser experiments need no server, and the Code Lab needs only the local FastAPI process. It is **not** ready for public deployment with the Code Lab enabled:

### Blockers for a public deployment

- Runs execute in the API process: there is no sandbox, memory limit or CPU limit. Use one subprocess (or container) per run, with resource limits and a hard kill.
- The time budget is checked between template lines, so it cannot interrupt a long library call.
- The global lock lets one slow run block every other user. There is no rate limiting or authentication.
- Templates run with full builtins. That is safe only because templates are trusted repository files; never accept source code from clients.
