import type { Metadata } from "next";
import Link from "next/link";
import { DatasetCard } from "@/components/data/DatasetCard";
import { Tex, TexBlock } from "@/components/math/Tex";
import { Exercise, Figure, Lead, LessonLayout, SpecTable, TryIt } from "@/components/ui/lesson";
import { Callout, Expand, SectionHeading } from "@/components/ui/primitives";
import { iris2D } from "@/lib/data/real";
import { clusterSyntheticSpec } from "@/lib/data/synthetic";
import { fmt } from "@/lib/format";
import { agreement, generateClusters, runKMeans, type KMeansRun } from "@/lib/ml/kmeans";
import { LloydCycleDiagram } from "@/labs/k-means/diagrams";
import { KMeans3DExplorer } from "@/labs/k-means/KMeans3DExplorer";
import { LessonFailures, LessonLloyd, LessonLocalMinimum } from "@/labs/k-means/LessonWidgets";

export const metadata: Metadata = {
  title: "K-Means Clustering",
  description: "Lloyd's algorithm, its convergence guarantee, local minima, initialization, choosing K, and failure cases.",
};

const linkCls = "text-accent underline underline-offset-2";
const code = "font-mono text-[13px]";

/** Best of 10 k-means++ runs on two Iris features, and its agreement with the species (computed at build time). */
function irisResult(features: [0 | 1 | 2 | 3, 0 | 1 | 2 | 3]) {
  const { X, species } = iris2D(features);
  let best: KMeansRun | null = null;
  for (let s = 0; s < 10; s++) {
    const r = runKMeans(X, 3, { method: "kmeans++", seed: s });
    if (!best || r.inertia < best.inertia) best = r;
  }
  return { agree: agreement(best!.labels, species, 3), J: best!.inertia };
}

export default function KMeansLesson() {
  const lesson = generateClusters("blobs", 90, 3, 1);
  const petal = irisResult([2, 3]);
  const sepal = irisResult([0, 1]);
  return (
    <LessonLayout
      topic="k-means"
      prerequisites="vectors, Euclidean distance, the mean · about 35 minutes"
      next={
        <>
          <Link href="/learn/machine-learning/logistic-regression" className="text-fg-2 hover:text-fg">
            ← Logistic regression
          </Link>
          <span className="text-fg-3">Next: principal component analysis (planned)</span>
        </>
      }
    >
      {/* 1 */}
      <SectionHeading id="problem">Problem and data</SectionHeading>
      <Lead>
        Given unlabelled points, find <Tex>K</Tex> groups of points that are close to each other. K-Means summarizes each group by one prototype, its <b className="font-medium text-fg">centroid</b> <Tex>{"\\mu_j"}</Tex>, and puts every point in the group of its nearest centroid. It is used for segmentation (customers, documents, image regions), for compression (replace each point by its centroid, e.g. reduce an image to K colours) and as a first look at structure in data.
      </Lead>
      <div className="prose-lab">
        <p>
          The data are <Tex>n</Tex> points with <Tex>d</Tex> features, the rows of <Tex>{"X \\in \\mathbb R^{n \\times d}"}</Tex>. One sample is one row <Tex>{"x_i \\in \\mathbb R^d"}</Tex>. There is no target: this is <b>unsupervised</b> learning.
        </p>
      </div>
      <div className="overflow-x-auto">
        <table className="w-full text-left text-[14px]">
          <thead className="border-b border-line text-[12px] text-fg-3">
            <tr>
              <th className="py-2 pr-4 font-medium" />
              <th className="py-2 pr-4 font-medium">Classification (supervised)</th>
              <th className="py-2 pr-4 font-medium">Clustering (unsupervised)</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-line">
            <tr>
              <td className="py-2 pr-4 text-fg-2">Data</td>
              <td className="py-2 pr-4">
                Pairs <Tex>{"(x_i, y_i)"}</Tex>
              </td>
              <td className="py-2 pr-4">
                Points <Tex>{"x_i"}</Tex> only
              </td>
            </tr>
            <tr>
              <td className="py-2 pr-4 text-fg-2">Labels</td>
              <td className="py-2 pr-4">Given, with a fixed meaning (&ldquo;spam&rdquo;)</td>
              <td className="py-2 pr-4">Produced by the algorithm; arbitrary ids that can be renumbered</td>
            </tr>
            <tr>
              <td className="py-2 pr-4 text-fg-2">Evaluation</td>
              <td className="py-2 pr-4">Accuracy on held-out labelled data</td>
              <td className="py-2 pr-4">Internal criteria (J, silhouette) or usefulness downstream</td>
            </tr>
          </tbody>
        </table>
      </div>
      <p className="mt-4 mb-2 text-[14px] text-fg-2">The lesson&apos;s figures use this dataset; its generating groups are kept only to compare against.</p>
      <DatasetCard spec={clusterSyntheticSpec("blobs", "Separated blobs", 90, 3, 1)} columns={["x₁", "x₂", "group"]} rows={lesson.X.map((p, i) => [p[0], p[1], String(lesson.truth[i] + 1)])} />

      {/* 2 */}
      <SectionHeading id="objective">The objective</SectionHeading>
      <Lead>
        A clustering is a label <Tex>{"c_i \\in \\{1,\\dots,K\\}"}</Tex> for every point plus K centroids. K-Means minimizes the <b className="font-medium text-fg">within-cluster sum of squares</b> (scikit-learn: <code className={code}>inertia_</code>):
      </Lead>
      <TexBlock>{"J(c, \\mu) = \\sum_{i=1}^{n} \\lVert x_i - \\mu_{c_i} \\rVert^2 = \\sum_{j=1}^{K} \\sum_{i \\in C_j} \\lVert x_i - \\mu_j \\rVert^2, \\qquad C_j = \\{\\, i : c_i = j \\,\\},\\quad \\lVert x - \\mu\\rVert^2 = \\sum_{k=1}^{d}(x_k - \\mu_k)^2"}</TexBlock>
      <SpecTable
        caption="There is no gradient and no learning rate: both the labels and the centroids are found by exact minimization, alternately."
        rows={[
          { symbol: "X", name: "data points", shape: "\\mathbb R^{n\\times d}", role: "data", how: "given" },
          { symbol: "\\mu", name: "centroids", shape: "\\mathbb R^{K\\times d}", role: "param", how: "initialized (randomly, with a seed), then updated to cluster means" },
          { symbol: "c", name: "labels (assignments)", shape: "\\{1,\\dots,K\\}^{n}", role: "computed", how: "nearest centroid; a discrete variable that J is also minimized over" },
          { symbol: "D", name: "squared distances", shape: "\\mathbb R^{n\\times K}", role: "computed", how: "recomputed in every iteration" },
          { symbol: "J", name: "objective (inertia)", shape: "\\mathbb R", role: "computed", how: "after each half-step" },
          { symbol: "K", name: "number of clusters", shape: "\\mathbb N", role: "hyper", how: "chosen; see Choosing K" },
          { symbol: "\\text{init, seed}", name: "initialization method and seed", shape: "", role: "hyper", how: "chosen; decide where the algorithm ends" },
        ]}
      />
      <div className="prose-lab">
        <p>
          Small J means every point is near its centroid. Finding the global minimum is NP-hard in general, so K-Means uses a local search. Because distances add the squared differences of all features, a feature on a larger scale dominates J: standardize features or choose their units deliberately.
        </p>
      </div>
      <Expand title="Equivalent form: average pairwise distance inside clusters">
        <p>For one cluster with mean <Tex>{"\\bar x_j"}</Tex>,</p>
        <TexBlock>{"\\sum_{i \\in C_j} \\lVert x_i - \\bar x_j \\rVert^2 = \\frac{1}{2|C_j|} \\sum_{i \\in C_j}\\sum_{i' \\in C_j} \\lVert x_i - x_{i'} \\rVert^2."}</TexBlock>
        <p>So, at the optimal centroids, minimizing J is the same as minimizing size-weighted squared distances between points of the same cluster. No centroid is needed to state the goal; it is a convenient summary.</p>
      </Expand>

      {/* 3 */}
      <SectionHeading id="lloyd">Lloyd&apos;s algorithm</SectionHeading>
      <Lead>Minimize J over the labels and the centroids in turn. Each half-step is an exact minimization over one block of variables:</Lead>
      <TexBlock>{"\\textbf{assign:}\\quad c_i^{(t)} = \\arg\\min_{j} \\lVert x_i - \\mu_j^{(t-1)} \\rVert^2 \\qquad\\qquad \\textbf{update:}\\quad \\mu_j^{(t)} = \\frac{1}{|C_j^{(t)}|} \\sum_{i \\in C_j^{(t)}} x_i"}</TexBlock>
      <LloydCycleDiagram />
      <div className="prose-lab">
        <ul>
          <li>
            The boundary between two centroids is their <b>perpendicular bisector</b>, so each cluster region is an intersection of half-planes (a Voronoi cell) and therefore convex.
          </li>
          <li>
            <b>Ties</b> in the assignment go to the lowest index (as <code>np.argmin</code>). An <b>empty cluster</b> has no mean; here and in the NumPy Code Lab it keeps its previous centroid, whereas scikit-learn relocates it to a point far from its centre.
          </li>
          <li>
            <b>Stopping:</b> after the first iteration in which no label changes (scikit-learn with <code>tol=0</code>), or after <code>max_iter</code> iterations. In the second case the returned labels are recomputed for the returned centroids, so labels and centroids always belong together.
          </li>
        </ul>
      </div>
      <Expand title="Why each half-step minimizes J">
        <p>
          <b>Assignment.</b> For fixed <Tex>\mu</Tex>, J is a sum of independent terms <Tex>{"\\lVert x_i - \\mu_{c_i}\\rVert^2"}</Tex>, each minimized by choosing the nearest centroid.
        </p>
        <p>
          <b>Update.</b> For fixed labels, J separates over clusters. For a cluster with mean <Tex>{"\\bar x"}</Tex> and any <Tex>\mu</Tex>:
        </p>
        <TexBlock>{"\\sum_{i \\in C} \\lVert x_i - \\mu \\rVert^2 = \\sum_{i \\in C} \\lVert x_i - \\bar x \\rVert^2 + |C|\\,\\lVert \\bar x - \\mu \\rVert^2,"}</TexBlock>
        <p>
          because the cross term <Tex>{"2(\\bar x - \\mu)^\\top \\sum_i (x_i - \\bar x)"}</Tex> vanishes. The second term is zero exactly at <Tex>{"\\mu = \\bar x"}</Tex>: the mean is the unique minimizer.
        </p>
      </Expand>
      <Figure title="Step through Lloyd's algorithm (click a point to see its distances)">
        <LessonLloyd />
      </Figure>

      {/* 4 */}
      <SectionHeading id="convergence">Convergence and local minima</SectionHeading>
      <Callout title="Guarantee: J never increases, and the algorithm stops">
        <TexBlock>{"J(c^{(t)}, \\mu^{(t-1)}) \\;\\ge\\; J(c^{(t)}, \\mu^{(t)}) \\;\\ge\\; J(c^{(t+1)}, \\mu^{(t)})"}</TexBlock>
        Each half-step minimizes J over one block of variables, so it cannot increase J. There are finitely many labelings and none can repeat (expand below), so the algorithm stops after finitely many iterations.
      </Callout>
      <Expand title="Proof that it terminates">
        <p>
          Suppose a complete iteration leaves J unchanged. Then the update was an equality, so every non-empty cluster&apos;s centroid already equalled its mean (the minimizer is unique); empty clusters keep theirs. The centroids did not move, so the next assignment, which is deterministic, reproduces the same labels and the loop stops.
        </p>
        <p>
          Hence J strictly decreases in every iteration except the last ones. A labeling can therefore never repeat, and there are at most <Tex>{"K^n"}</Tex> labelings. In practice a few dozen iterations suffice, although inputs that need exponentially many iterations exist.
        </p>
      </Expand>
      <div className="prose-lab">
        <p>
          <b>What is not guaranteed:</b> the global minimum. The algorithm stops at a <i>fixed point</i>, where every point is in its nearest cluster and every centroid is its cluster&apos;s mean. A typical bad fixed point puts two centroids in one true cluster and one centroid between two others; no single half-step can repair it.
        </p>
      </div>
      <Figure title="Same data, same K, two random starts">
        <LessonLocalMinimum />
      </Figure>

      {/* 5 */}
      <SectionHeading id="initialization">Initialization</SectionHeading>
      <div className="prose-lab">
        <ul>
          <li>
            <b>Random points</b> (Forgy): K distinct data points. Simple; often puts two centroids in one cluster.
          </li>
          <li>
            <b>Uniform in the bounding box</b>: centroids can land far from all data and end up with empty clusters.
          </li>
          <li>
            <b>k-means++</b>: draw the first centroid uniformly from the data, then each next one with probability
            <TexBlock>{"P(x_i) = \\frac{D(x_i)^2}{\\sum_{i'} D(x_{i'})^2}, \\qquad D(x) = \\min_{\\text{chosen } \\mu} \\lVert x - \\mu \\rVert ."}</TexBlock>
            Spread-out starts become likely. Guarantee (Arthur &amp; Vassilvitskii, 2007): the <i>expected</i> J of the initialization alone is at most <Tex>{"8(\\ln K + 2)"}</Tex> times the optimum; it holds in expectation, not for every run. If the data have fewer distinct points than K, every <Tex>{"D(x)"}</Tex> eventually becomes 0 and the sum is 0; both implementations here then draw uniformly, which makes two centroids coincide and leaves one cluster empty. scikit-learn&apos;s <code>&quot;k-means++&quot;</code> is a greedy variant that tries several candidates per step and keeps the best.
          </li>
          <li>
            <b>Restarts</b>: run several initializations and keep the lowest J (scikit-learn&apos;s <code>n_init</code>). This reduces, but does not remove, the risk of a poor local minimum.
          </li>
        </ul>
      </div>
      <TryIt href="/labs/k-means#initialization">30 initializations per method on the same data: compare the distribution of the final J and pick any run to replay it.</TryIt>

      {/* 6 */}
      <SectionHeading id="choosing-k">Choosing K</SectionHeading>
      <Lead>
        J cannot choose K: the best achievable value <Tex>{"J^*(K)"}</Tex> never increases with K (exercise 2), and <Tex>{"J^*(n) = 0"}</Tex> with one centroid per point.
      </Lead>
      <div className="prose-lab">
        <ul>
          <li>
            <b>Elbow:</b> look for the K after which <Tex>{"J^*"}</Tex> stops dropping sharply. Often ambiguous.
          </li>
          <li>
            <b>Silhouette:</b> for point i, with <Tex>{"a_i"}</Tex> the mean distance to the other points of its cluster and <Tex>{"b_i"}</Tex> the smallest mean distance to the points of another cluster,
            <TexBlock>{"s_i = \\frac{b_i - a_i}{\\max(a_i, b_i)} \\in [-1, 1],\\qquad s_i = 0 \\text{ if } |C_{c_i}| = 1."}</TexBlock>
            Pick a K with a high mean <Tex>{"s_i"}</Tex>. It is undefined for K = 1, so it cannot say that there is no cluster structure.
          </li>
          <li>
            <b>Purpose:</b> in practice the use of the clusters (segments a team can act on, a colour budget) often fixes K.
          </li>
        </ul>
      </div>
      <TryIt href="/labs/k-means#choosing-k">Elbow and silhouette curves for any dataset in the playground, computed from the best of 8 k-means++ runs per K.</TryIt>

      {/* 7 */}
      <SectionHeading id="more-features">More than two features</SectionHeading>
      <Lead>
        Nothing in Lloyd&apos;s algorithm depends on <Tex>d</Tex>: the distance sums over all features and each centroid averages every feature separately.
      </Lead>
      <div className="prose-lab">
        <p>
          The data below have three features and three generating groups. Two groups share their centre in <Tex>x_1</Tex> and <Tex>x_2</Tex> and differ only in <Tex>x_3</Tex>. Step through a run, then press <i>Top view</i>: the projection onto <Tex>{"(x_1, x_2)"}</Tex> shows those two groups as a single blob. A plot of two features can hide structure that the algorithm, using all features, finds.
        </p>
      </div>
      <Figure title="Lloyd's algorithm with three features">
        <KMeans3DExplorer />
      </Figure>

      {/* 8 */}
      <SectionHeading id="limitations">Assumptions and failure cases</SectionHeading>
      <div className="prose-lab">
        <ul>
          <li>
            <b>Round, similar-size clusters.</b> K-Means behaves like a mixture of Gaussians with equal, isotropic variances and hard assignments. Elongated or unequal clusters are cut along bisectors. Gaussian mixture models relax this.
          </li>
          <li>
            <b>Convex cells only.</b> Rings, moons and other non-convex shapes cannot be single clusters (exercise 3); density-based (DBSCAN) or spectral methods can.
          </li>
          <li>
            <b>Scale.</b> Euclidean distance mixes units: standardize features first, or one feature dominates.
          </li>
          <li>
            <b>Outliers.</b> Squared distances let a few far points drag a mean. K-medoids and K-medians are more robust.
          </li>
          <li>
            <b>Always K clusters.</b> Even uniform noise is split into K &ldquo;clusters&rdquo;.
          </li>
        </ul>
      </div>
      <Figure title="Best of 10 k-means++ runs on data that violates the assumptions">
        <LessonFailures />
      </Figure>
      <div className="prose-lab">
        <p>
          <b>Real data.</b> On Fisher&apos;s Iris measurements (150 flowers, 3 species), K = 3 on petal length and width matches the species for {fmt(100 * petal.agree, 0)} % of the flowers under the best relabelling (best of 10 k-means++ runs, J = {fmt(petal.J, 2)}): setosa is separated, versicolor and virginica overlap. On sepal length and width the agreement drops to {fmt(100 * sepal.agree, 0)} %. The species were not used for fitting; they only show that low J and &ldquo;the right groups&rdquo; are different things. Both datasets are in the <Link href="/labs/k-means#algorithm">playground</Link>.
        </p>
      </div>

      {/* 9 */}
      <SectionHeading id="implementation">Implementation</SectionHeading>
      <Lead>The Code Lab runs two implementations on the same seeded data and records each step for inspection.</Lead>
      <div className="mt-4 overflow-x-auto">
        <table className="w-full text-left text-[14px]">
          <thead className="border-b border-line text-[12px] text-fg-3">
            <tr>
              <th className="py-2 pr-4 font-medium">Version</th>
              <th className="py-2 pr-4 font-medium">Computed by</th>
              <th className="py-2 pr-4 font-medium">What you can inspect</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-line">
            <tr>
              <td className="py-2.5 pr-4">
                <Link className={linkCls} href="/code-lab/k-means?framework=numpy">
                  NumPy
                </Link>
              </td>
              <td className="py-2.5 pr-4">Our own Lloyd loop</td>
              <td className="py-2.5 pr-4">Distance matrix, labels, membership sums, centroids, J after every half-step</td>
            </tr>
            <tr>
              <td className="py-2.5 pr-4">
                <Link className={linkCls} href="/code-lab/k-means?framework=sklearn">
                  scikit-learn
                </Link>
              </td>
              <td className="py-2.5 pr-4">
                <code className={code}>KMeans.fit</code> (compiled code)
              </td>
              <td className="py-2.5 pr-4">
                Only <code className={code}>cluster_centers_</code>, <code className={code}>labels_</code>, <code className={code}>inertia_</code>, <code className={code}>n_iter_</code>, <code className={code}>transform</code>; iterations are not traced
              </td>
            </tr>
          </tbody>
        </table>
      </div>
      <p className="mt-3 text-[14px] text-fg-3">
        With the same initial centroids, <code className="font-mono">tol=0</code> and the same <code className="font-mono">max_iter</code>, both give identical labels, centroids, inertia and iteration counts as long as no cluster becomes empty (where their rules differ). The test suite checks this.
      </p>

      {/* 10 */}
      <SectionHeading id="exercises">Exercises</SectionHeading>
      <ol className="mt-2">
        <Exercise
          n={1}
          solution={
            <>
              <p>
                Iteration 1: labels (1, 2, 2, 2), <Tex>{"J = 0 + 0 + 9 + 16 = 25"}</Tex>. Update: <Tex>{"\\mu_1 = 0,\\ \\mu_2 = 10/3"}</Tex>, <Tex>{"J = 49/9 + 4/9 + 25/9 = 78/9 \\approx 8.67"}</Tex>.
              </p>
              <p>
                Iteration 2: the point 1 is nearer to 0 (distance² 1) than to 10/3 (49/9), so labels become (1, 1, 2, 2), <Tex>{"J = 1 + 4/9 + 25/9 = 38/9 \\approx 4.22"}</Tex>. Update: <Tex>{"\\mu = (0.5, 4.5)"}</Tex>, <Tex>{"J = 1"}</Tex>.
              </p>
              <p>Iteration 3: no label changes, so the algorithm stops with J = 1. The sequence 25, 8.67, 4.22, 1 never increases.</p>
            </>
          }
        >
          <p>
            Points on a line at 0, 1, 4, 5 with K = 2 and initial centroids <Tex>{"\\mu_1 = 0,\\ \\mu_2 = 1"}</Tex>. Run Lloyd&apos;s algorithm by hand and record J after every half-step.
          </p>
        </Exercise>
        <Exercise
          n={2}
          solution={
            <p>
              Take an optimal solution with K clusters. Unless <Tex>{"J^*(K) = 0"}</Tex>, some point <Tex>{"x_i"}</Tex> differs from its centroid. Add a centroid at <Tex>{"x_i"}</Tex> and keep everything else: that term drops to 0 and no other term grows, so <Tex>{"J^*(K+1) \\le J^*(K)"}</Tex>, strictly if <Tex>{"J^*(K) > 0"}</Tex>.
            </p>
          }
        >
          <p>
            Show that <Tex>{"J^*(K+1) \\le J^*(K)"}</Tex>. Why does this make J useless for choosing K on its own?
          </p>
        </Exercise>
        <Exercise
          n={3}
          solution={
            <p>
              Every K-Means cluster is a Voronoi cell, which is convex. A convex set containing the whole outer ring contains its convex hull, i.e. the whole disk, including the inner ring. So no K = 2 clustering separates the rings. Fixes: transform the features (e.g. use the radius <Tex>{"\\lVert x \\rVert"}</Tex>), or use a method that allows non-convex clusters, such as spectral clustering or DBSCAN.
            </p>
          }
        >
          <p>Prove that K-Means with K = 2 cannot separate two concentric rings, whatever the initialization. Suggest a fix.</p>
        </Exercise>
        <Exercise
          n={4}
          solution={
            <p>
              Distances are dominated by the feature with the largest spread. If income is in dollars (spread ≈ 10⁴) and age in years (spread ≈ 10), the clusters are essentially income bands. Standardize each feature, <Tex>{"(x - \\bar x)/s"}</Tex>, or choose weights that reflect what &ldquo;similar&rdquo; should mean.
            </p>
          }
        >
          <p>Customers are described by yearly income (dollars) and age (years). What will K-Means find without preprocessing, and why?</p>
        </Exercise>
      </ol>
    </LessonLayout>
  );
}
