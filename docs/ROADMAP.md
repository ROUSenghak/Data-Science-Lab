# Roadmap

Ordered by dependency: each topic reuses what the previous one introduced.

## Done

All published topics have a lesson, a browser playground and a Python Code Lab, with numerical tests on both sides.

| Topic | Delivered |
|---|---|
| Linear regression | Lesson, playground (GD explorer, comparison, 2D/3D loss landscape, diabetes data), Code Lab (NumPy, PyTorch, scikit-learn). |
| K-Means | Lesson, playground (Lloyd stepper in 2D/3D, initialization, elbow/silhouette, failure cases, Iris), Code Lab (NumPy, scikit-learn). |
| **Logistic regression** | Lesson (sigmoid and log-odds, cross-entropy as Bernoulli likelihood, why not squared error, GD and Newton/L-BFGS, one step by hand, held-out evaluation, thresholds as cost decisions, ROC/AUC, calibration, failure cases, exercises); playground (decision boundary during GD with exact probability bands and the generating model's boundary, Breast Cancer pipeline with 2 vs 30 features, threshold/ROC/calibration explorer, XOR with and without x₁x₂, accuracy paradox, ‖w‖ growth on separable data); Code Lab (NumPy GD, PyTorch `BCEWithLogitsLoss` + SGD with weight decay on weights only, scikit-learn `LogisticRegression` with an independent optimality check). Infrastructure: `lib/data/split.ts` (seeded stratified split, train-only scaler) with a Python port and a cross-language test; `lib/ml/metrics.ts`. |
| **MLP and backpropagation** | Lesson (why a hidden layer, model and shapes, activations, computational graph, backprop in matrix form, one backward pass by hand, training and hidden features, initialization, failure cases, exercises); playground (training explorer on XOR/moons/circles with a stratified held-out split, hidden-unit maps and probability map per epoch, node-by-node backprop on a 2-2-1 network, initialization scales, dead ReLUs); Code Lab (NumPy with hand-written backprop, PyTorch `nn.Sequential` + autograd from the same initial weights). |

Deviations from the logistic-regression plan, and why:
- The pipeline diagram is a new `LogRegPipelineDiagram`, not an extension of the linear-regression one: the extra nodes (logits, σ, labels) did not fit the existing layout.
- The Code Lab uses two Breast Cancer features (or all 30 in scikit-learn): a 30-feature training matrix exceeds the trace limit (`MAX_ARRAY_LEN = 2000`).
- A PR curve was not added: ROC, calibration and the confusion-matrix rates cover the lesson's claims; the imbalance case states that PR curves are the alternative.
- The real data turned out to be linearly separable with 30 features, so the "unregularized separable data" failure case is shown on real data as well as on the synthetic set.

Deviations from the MLP plan, and why:
- MNIST is deferred: it needs the lazy-dataset infrastructure below. The 2-D datasets show every hidden unit and the whole boundary, which an image dataset cannot.
- One hidden layer only. The lesson states how depth generalizes (each layer repeats the same two backward products); the Code Lab traces stay small.
- The Code Lab traces per-unit summaries of the hidden layer instead of the n × H matrices (size); the browser recomputes and checks them.
- Plain full-batch gradient descent; optimizers (momentum, Adam) remain a separate planned topic.

## Then

| # | Topic | Data | Key demos and figures | Diagram | Compute |
|---|---|---|---|---|---|
| 2 | **MLP on MNIST** | MNIST subset (lazy download, 5–10k images) | Learned first-layer weights as images, misclassifications | Layer stack with shapes | PyTorch with layer-level summaries (norms, histograms) instead of full tensors |
| 3 | **CNN** | MNIST / Fashion-MNIST (real images only) | A 3×3 kernel on a 6×6 image by hand; learned filters; feature maps of chosen images; misclassifications; rotation and translation sensitivity | Kernel sliding with shapes (C×H×W) and the layer stack | Small pretrained model plus recorded training trace (labelled as such); live inference on transformed inputs |
| 4 | **RNN, LSTM, GRU** | Sine and copy/memory tasks (synthetic); one public energy or weather series with a chronological split | Hidden-state evolution, gradient norm across time steps (vanishing), gate values over a sequence | Unrolled cell with one shared weight set; LSTM gates and cell state | PyTorch, small hidden sizes; recorded traces for longer runs |
| 5 | **Attention and Transformer** | A few short sentences with a fixed toy vocabulary; then a small public corpus | Q, K, V for 4 tokens computed by hand; attention matrix; masking; positional encodings | Q/K/V → scores → softmax → weighted sum, kept apart from learned embeddings | Browser for the 4-token example; a small pretrained model for inspection (labelled) |
| 6 | **GNN** | 5-node graph by hand; Karate Club; Cora (lazy download) | Message passing round by round; over-smoothing as depth grows | Neighbourhood aggregation with shared weights | Browser for the 5-node graph; PyTorch for Cora |
| 7 | **Autoencoders and generative models** | 2-D distributions (moons, spirals, mixtures); MNIST | Reconstructions and latent space (AE); KL term and samples (VAE); mode collapse (GAN); forward noising versus learned denoising (diffusion); density transformation (flows) | One diagram per framework. The deterministic AE is not labelled as a probabilistic generative model. | 2-D models live in the browser or a short Python run; image models as recorded traces or pretrained |

Supporting topics to add alongside: PCA ( reuses the Iris data and the 3D foundation), regularized regression, cross-validation and data leakage, optimizers (SGD, momentum, Adam) on the existing loss-surface views.

## Infrastructure needed before the deep-learning topics

1. **Sandboxed execution**: one subprocess or container per run, with CPU, memory and time limits and a hard kill. This is a blocker for any public deployment (README, *Blockers for a public deployment*).
2. **Lazy datasets**: download into a cache with a checksum and a UI state for "not downloaded"; small deterministic subsets for interactive use.
3. **Tensor summaries in traces**: shapes, norms, histograms and selected slices, not whole tensors. Plus a tensor inspector component that shows them.
4. **Recorded runs**: a format for replaying real training traces, stored with the seed, code version and environment, and labelled "recorded" in the UI.
5. **Real data in the Code Lab**: a template parameter that selects a bundled real dataset (e.g. the diabetes BMI data, which shows the centering effect in real NumPy too).
