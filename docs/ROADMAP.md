# Roadmap

Ordered by dependency: each topic reuses what the previous one introduced. Nothing here is implemented yet.

## Next: logistic regression

It is the smallest step from linear regression: the same pipeline diagram with a sigmoid, a new loss, and no closed form. It also introduces classification metrics and train/test splits.

| Aspect | Plan |
|---|---|
| Data | Synthetic 2-D Gaussian classes with controllable overlap, plus a linearly separable set (shows weights diverging without regularization). Real: Breast Cancer Wisconsin (569 × 30, in scikit-learn, CC BY 4.0), two standardized features for plots and all 30 for the applied run. |
| Controlled demos | Sigmoid and log-odds. Cross-entropy versus squared error on probabilities (why MSE is a poor loss here). Gradient `Xᵀ(σ(Xw) − y)/n` checked against finite differences. Decision boundary moving during gradient descent. |
| Diagram | `LinRegPipelineDiagram` extended: logit → σ → probability → cross-entropy → gradient → update. |
| Compute | Browser (TypeScript) for 2-D; Code Lab: NumPy GD, PyTorch `BCEWithLogitsLoss`, scikit-learn `LogisticRegression` (lbfgs, its `n_iter_` only). |
| Evaluation | Stratified train/test split with a fixed seed; accuracy, ROC/AUC, calibration; the threshold as a decision, not a model property. |
| Failure cases | Separable data (‖w‖ → ∞ without L2), class imbalance (accuracy paradox), nonlinear boundary (XOR). |
| Infrastructure | `DatasetSpec.split` gets an actual split implementation in `lib/data` (deterministic, stratified), tested for leakage (no shared indices; scaling fitted on train only). |

## Then

| # | Topic | Data | Key demos and figures | Diagram | Compute |
|---|---|---|---|---|---|
| 2 | **MLP and backpropagation** | XOR, two moons, circles; MNIST subset (lazy download, 5–10k images) | Hidden-unit activations, decision boundary per epoch, a computational graph with values forward and gradients backward, dead ReLUs, initialization scale | Computational graph (solid forward, dashed backward; shared weights marked) | Browser autograd on scalars for XOR; PyTorch in the Code Lab with layer-level summaries (norms, histograms) instead of full tensors |
| 3 | **CNN** | MNIST / Fashion-MNIST (real images only) | A 3×3 kernel on a 6×6 image by hand; learned filters; feature maps of chosen images; misclassifications; rotation and translation sensitivity | Kernel sliding with shapes (C×H×W) and the layer stack | Small pretrained model plus recorded training trace (labelled as such); live inference on transformed inputs |
| 4 | **RNN, LSTM, GRU** | Sine and copy/memory tasks (synthetic); one public energy or weather series with a chronological split | Hidden-state evolution, gradient norm across time steps (vanishing), gate values over a sequence | Unrolled cell with one shared weight set; LSTM gates and cell state | PyTorch, small hidden sizes; recorded traces for longer runs |
| 5 | **Attention and Transformer** | A few short sentences with a fixed toy vocabulary; then a small public corpus | Q, K, V for 4 tokens computed by hand; attention matrix; masking; positional encodings | Q/K/V → scores → softmax → weighted sum, kept apart from learned embeddings | Browser for the 4-token example; a small pretrained model for inspection (labelled) |
| 6 | **GNN** | 5-node graph by hand; Karate Club; Cora (lazy download) | Message passing round by round; over-smoothing as depth grows | Neighbourhood aggregation with shared weights | Browser for the 5-node graph; PyTorch for Cora |
| 7 | **Autoencoders and generative models** | 2-D distributions (moons, spirals, mixtures); MNIST | Reconstructions and latent space (AE); KL term and samples (VAE); mode collapse (GAN); forward noising versus learned denoising (diffusion); density transformation (flows) | One diagram per framework. The deterministic AE is not labelled as a probabilistic generative model. | 2-D models live in the browser or a short Python run; image models as recorded traces or pretrained |

Supporting topics to add alongside: PCA (after logistic regression; reuses the Iris data and the 3D foundation), regularized regression, cross-validation and data leakage, optimizers (SGD, momentum, Adam) on the existing loss-surface views.

## Infrastructure needed before the deep-learning topics

1. **Sandboxed execution**: one subprocess or container per run, with CPU, memory and time limits and a hard kill. This is a blocker for any public deployment (README, *Blockers for a public deployment*).
2. **Lazy datasets**: download into a cache with a checksum and a UI state for "not downloaded"; small deterministic subsets for interactive use.
3. **Tensor summaries in traces**: shapes, norms, histograms and selected slices, not whole tensors. Plus a tensor inspector component that shows them.
4. **Recorded runs**: a format for replaying real training traces, stored with the seed, code version and environment, and labelled "recorded" in the UI.
5. **Real data in the Code Lab**: a template parameter that selects a bundled real dataset (e.g. the diabetes BMI data, which shows the centering effect in real NumPy too).
