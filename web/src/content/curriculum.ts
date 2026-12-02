/**
 * Single source of truth for what exists on the site.
 *
 * - `TOPICS`: published topics. Each has a lesson and, optionally, a browser Playground and a
 *   Python Code Lab. `TopicNav` and the catalogue pages read from here, so a new environment
 *   appears everywhere once it is registered.
 * - `PLANNED`: the internal curriculum roadmap. Shown only in one collapsed list on /learn and
 *   never linked, so the interface is not filled with inaccessible lessons.
 */

export type Environment = "learn" | "playground" | "codeLab";

export interface Topic {
  slug: string;
  title: string;
  /** Module the topic belongs to (one of `PLANNED`'s module titles). */
  module: string;
  /** One line: the question the topic answers. */
  summary: string;
  learn: string;
  playground?: string;
  codeLab?: string;
  /** Python implementations in the Code Lab, for labels. */
  frameworks?: string[];
  /** In-page sections, for the lesson's table of contents and site search. */
  sections: { id: string; title: string }[];
  /** Playground sections, for site search. */
  playgroundSections?: { id: string; title: string; keywords?: string }[];
}

export const LINEAR_REGRESSION_SECTIONS = [
  { id: "problem", title: "Problem and data" },
  { id: "model", title: "Model and specification" },
  { id: "loss", title: "Mean squared error" },
  { id: "closed-form", title: "Least squares in closed form" },
  { id: "gradient-descent", title: "Gradient descent" },
  { id: "numerical-example", title: "One step by hand" },
  { id: "stability", title: "Learning rate and geometry" },
  { id: "limitations", title: "Assumptions and failure cases" },
  { id: "implementation", title: "Implementation" },
  { id: "exercises", title: "Exercises" },
];

export const LOGISTIC_REGRESSION_SECTIONS = [
  { id: "problem", title: "Problem and data" },
  { id: "model", title: "Model and specification" },
  { id: "sigmoid", title: "Sigmoid and log-odds" },
  { id: "loss", title: "Cross-entropy" },
  { id: "gradient-descent", title: "Gradient descent" },
  { id: "numerical-example", title: "One step by hand" },
  { id: "evaluation", title: "Evaluation and thresholds" },
  { id: "limitations", title: "Assumptions and failure cases" },
  { id: "implementation", title: "Implementation" },
  { id: "exercises", title: "Exercises" },
];

export const MLP_SECTIONS = [
  { id: "problem", title: "Why a hidden layer" },
  { id: "model", title: "Model and specification" },
  { id: "graph", title: "Computational graph and chain rule" },
  { id: "backprop", title: "Backpropagation in matrix form" },
  { id: "numerical-example", title: "One backward pass by hand" },
  { id: "training", title: "Training and hidden features" },
  { id: "initialization", title: "Initialization" },
  { id: "limitations", title: "Failure cases" },
  { id: "implementation", title: "Implementation" },
  { id: "exercises", title: "Exercises" },
];

export const K_MEANS_SECTIONS = [
  { id: "problem", title: "Problem and data" },
  { id: "objective", title: "The objective" },
  { id: "lloyd", title: "Lloyd's algorithm" },
  { id: "convergence", title: "Convergence and local minima" },
  { id: "initialization", title: "Initialization" },
  { id: "choosing-k", title: "Choosing K" },
  { id: "more-features", title: "More than two features" },
  { id: "limitations", title: "Assumptions and failure cases" },
  { id: "implementation", title: "Implementation" },
  { id: "exercises", title: "Exercises" },
];

export const TOPICS: Topic[] = [
  {
    slug: "linear-regression",
    title: "Linear Regression",
    module: "Classical Machine Learning",
    summary: "Least squares in closed form and by gradient descent, and why the learning rate has a hard limit.",
    learn: "/learn/machine-learning/linear-regression",
    playground: "/labs/linear-regression",
    codeLab: "/code-lab/linear-regression",
    frameworks: ["NumPy", "PyTorch", "scikit-learn"],
    sections: LINEAR_REGRESSION_SECTIONS,
    playgroundSections: [
      { id: "fit-by-hand", title: "Fit a line by hand", keywords: "residual squared error slope intercept" },
      { id: "gradient-descent", title: "Learning rate and divergence", keywords: "learning rate eta diverge stability hessian eigenvalue" },
      { id: "compare", title: "Compare two learning rates", keywords: "learning rate comparison convergence speed zigzag oscillation condition number" },
      { id: "failure-cases", title: "Outliers and nonlinear data", keywords: "failure outlier misspecification residuals" },
      { id: "real-data", title: "Real data: diabetes progression and BMI", keywords: "diabetes real dataset centering condition number residuals" },
    ],
  },
  {
    slug: "logistic-regression",
    title: "Logistic Regression",
    module: "Classical Machine Learning",
    summary: "Probabilities from a linear score, the cross-entropy loss, and how to evaluate and threshold a classifier honestly.",
    learn: "/learn/machine-learning/logistic-regression",
    playground: "/labs/logistic-regression",
    codeLab: "/code-lab/logistic-regression",
    frameworks: ["NumPy", "PyTorch", "scikit-learn"],
    sections: LOGISTIC_REGRESSION_SECTIONS,
    playgroundSections: [
      { id: "boundary", title: "Decision boundary and gradient descent", keywords: "logistic sigmoid classification boundary probability learning rate regularization" },
      { id: "real-data", title: "Breast cancer: thresholds, ROC and calibration", keywords: "breast cancer wisconsin real dataset threshold roc auc calibration precision recall confusion matrix split standardize leakage" },
      { id: "failure-cases", title: "Logistic regression failure cases", keywords: "xor nonlinear class imbalance accuracy paradox separable regularization weights diverge" },
    ],
  },
  {
    slug: "k-means",
    title: "K-Means Clustering",
    module: "Classical Machine Learning",
    summary: "Lloyd's algorithm, why it always stops, why it can stop in the wrong place, and when its assumptions fail.",
    learn: "/learn/machine-learning/k-means",
    playground: "/labs/k-means",
    codeLab: "/code-lab/k-means",
    frameworks: ["NumPy", "scikit-learn"],
    sections: K_MEANS_SECTIONS,
    playgroundSections: [
      { id: "algorithm", title: "Lloyd's algorithm step by step", keywords: "kmeans assignment update centroid voronoi" },
      { id: "initialization", title: "Initialization and local minima", keywords: "kmeans k-means++ random seed init local minimum restarts n_init" },
      { id: "choosing-k", title: "Choosing K: elbow and silhouette", keywords: "kmeans number of clusters elbow silhouette inertia" },
      { id: "failure-cases", title: "K-Means failure cases", keywords: "kmeans non-spherical elongated rings moons unequal iris" },
    ],
  },
  {
    slug: "mlp",
    title: "MLP and Backpropagation",
    module: "Deep Learning Foundations",
    summary: "A hidden layer learns features that a linear model cannot; backpropagation computes every gradient with the chain rule in one backward pass.",
    learn: "/learn/deep-learning/mlp",
    playground: "/labs/mlp",
    codeLab: "/code-lab/mlp",
    frameworks: ["NumPy", "PyTorch"],
    sections: MLP_SECTIONS,
    playgroundSections: [
      { id: "training", title: "Training an MLP: hidden features and decision boundary", keywords: "mlp neural network hidden layer units moons circles xor tanh relu train test" },
      { id: "backprop", title: "Backpropagation node by node", keywords: "backpropagation chain rule computational graph autograd gradient" },
      { id: "initialization", title: "Initialization scale and symmetry", keywords: "initialization zero init symmetry saturation saddle plateau xavier" },
      { id: "dead-relu", title: "Dead ReLU units", keywords: "relu dead units learning rate" },
    ],
  },
];

export const topicBySlug = (slug: string): Topic => {
  const t = TOPICS.find((x) => x.slug === slug);
  if (!t) throw new Error(`unknown topic ${slug}`);
  return t;
};

/* ------------------------------------------------------------------ planned curriculum */

export interface PlannedModule {
  title: string;
  /** Topics in teaching order. Published topics appear here too, marked by their slug. */
  topics: (string | { published: string })[];
}

/**
 * The roadmap, by module. Architectures, learning frameworks, objectives and optimizers are kept
 * apart on purpose: e.g. "autoencoder" is an architecture trained by reconstruction, and only the
 * variational autoencoder is a probabilistic generative model.
 */
export const PLANNED: PlannedModule[] = [
  {
    title: "Mathematical Foundations",
    topics: ["Vectors, matrices and linear maps", "Eigenvalues and eigenvectors", "Derivatives, gradients and the chain rule", "Jacobians and Hessians", "Convexity and optimization"],
  },
  {
    title: "Probability and Statistics",
    topics: ["Random variables and distributions", "Maximum likelihood", "KL divergence", "Central limit theorem"],
  },
  {
    title: "Classical Machine Learning",
    topics: [
      { published: "linear-regression" },
      { published: "logistic-regression" },
      "Regularized regression (ridge, lasso)",
      "K-nearest neighbours",
      "Decision trees, random forests, gradient boosting",
      "Support vector machines",
      { published: "k-means" },
      "Gaussian mixture models (EM)",
      "DBSCAN",
      "Principal component analysis",
    ],
  },
  {
    title: "Deep Learning Foundations",
    topics: [
      { published: "mlp" },
      "Automatic differentiation",
      "SGD, momentum and Adam; samples, batches, iterations, epochs",
      "Initialization, normalization, dropout and regularization",
      "Generalization",
    ],
  },
  { title: "Neural Network Architectures", topics: ["Convolutional networks", "RNN, LSTM and GRU", "Attention and the Transformer", "Graph neural networks"] },
  {
    title: "Representation Learning and Generative Models",
    topics: ["Autoencoders (deterministic)", "Variational autoencoders", "Autoregressive models", "Generative adversarial networks", "Diffusion models", "Normalizing flows"],
  },
  {
    title: "Applied Data Science",
    topics: ["Preprocessing and feature engineering", "Cross-validation and data leakage", "Evaluation metrics and model selection", "Error analysis and reproducibility"],
  },
];

/** Guided projects, to be published once the lessons they depend on exist. Not linked anywhere yet. */
export const PLANNED_PROJECTS = [
  { title: "Predicting house prices", concepts: ["Linear regression", "Cross-validation", "Feature scaling"] },
  { title: "Customer segmentation", concepts: ["K-Means", "PCA", "Standardization"] },
  { title: "Forecasting energy demand", concepts: ["Time series", "Validation", "Regression"] },
];

/* ------------------------------------------------------------------ search */

export interface SearchEntry {
  title: string;
  href: string;
  kind: "Page" | "Lesson" | "Section" | "Playground" | "Code Lab";
  context?: string;
  keywords?: string;
}

export function searchIndex(): SearchEntry[] {
  const out: SearchEntry[] = [
    { title: "Home", href: "/", kind: "Page" },
    { title: "Learn: all topics", href: "/learn", kind: "Page", keywords: "curriculum catalogue topics lessons" },
    { title: "Playground: all experiments", href: "/labs", kind: "Page", keywords: "playground labs experiments interactive" },
    { title: "Code Lab: all experiments", href: "/code-lab", kind: "Page", keywords: "python numpy pytorch scikit-learn sklearn code execution trace" },
  ];
  for (const t of TOPICS) {
    out.push({ title: t.title, href: t.learn, kind: "Lesson", context: t.module, keywords: t.summary });
    for (const s of t.sections) out.push({ title: s.title, href: `${t.learn}#${s.id}`, kind: "Section", context: t.title });
    if (t.playground) {
      out.push({ title: `${t.title} playground`, href: t.playground, kind: "Playground", context: t.title, keywords: "browser interactive experiment" });
      for (const s of t.playgroundSections ?? []) out.push({ title: s.title, href: `${t.playground}#${s.id}`, kind: "Playground", context: t.title, keywords: s.keywords });
    }
    if (t.codeLab) {
      out.push({ title: `${t.title} Code Lab`, href: t.codeLab, kind: "Code Lab", context: t.title, keywords: `python ${(t.frameworks ?? []).join(" ")}` });
      for (const f of t.frameworks ?? []) {
        const key = f === "scikit-learn" ? "sklearn" : f.toLowerCase();
        out.push({ title: `${t.title} in ${f}`, href: `${t.codeLab}?framework=${key}`, kind: "Code Lab", context: t.title, keywords: `${key} python trace` });
      }
    }
  }
  return out;
}
