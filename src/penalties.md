# Penalties, Explanations & Feedback — Mathematical Reference

This document describes every penalty, explanation, and feedback type
implemented in the Causal Explanatory Learning framework at the
**mathematical level**.

Throughout, let:

- $W \in \mathbb{R}^{d \times d}$ be the weighted adjacency matrix of the
  estimated DAG.
- $A = |W|$ with $A_{ii} = 0$ be the entry-wise absolute value (soft
  adjacency).
- $T = (I - A)^{-1} - I$ be the **total causal effect matrix**, where
  $T_{ij}$ measures the total (direct + indirect) effect of node $j$ on
  node $i$ through all directed paths.
- $\lambda > 0$ be the penalty coefficient (`coeff`).

---

## 1  Edge-Level Penalties

### 1.1  No Causal Effect (`NoCausalEffectPenalty`)

**Semantics:**  "There is no causal effect from any source in $S$ to any
target in $T$."

**Penalty:**

$$
\mathcal{P}_{\text{no}}(W) = \lambda \sum_{(i,j) \in \mathcal{P}} T_{ij}^{\,2}
$$

where $\mathcal{P}$ is the set of (source, target) pairs specified by the
expert.

**Satisfied when:** $|T_{ij}| < \epsilon$ for all $(i,j) \in \mathcal{P}$,
with $\epsilon = 0.05$ by default.

**Effect:**  Pushes the total causal effect between specified pairs toward
zero. This suppresses both direct edges and indirect paths.

---

### 1.2  Has Causal Effect (`HasCausalEffectPenalty`)

**Semantics:**  "There **is** a causal effect from source(s) to target(s),
with total effect at least $\tau$."

**Penalty:**

$$
\mathcal{P}_{\text{has}}(W) = \lambda \sum_{(i,j) \in \mathcal{P}}
\bigl[\tau - |T_{ij}|\bigr]_+^2
$$

where $[\cdot]_+ = \max(\cdot, 0)$ is the hinge (ReLU).

**Satisfied when:** $|T_{ij}| \geq \tau$ for all $(i,j) \in \mathcal{P}$.

**Effect:**  Encourages the optimizer to maintain or create causal paths
(direct or indirect) between specified pairs, with a minimum strength
$\tau$.

---

## 2  Cluster-Level Penalties

### 2.1  No Cluster Causal Effect (`NoClusterCausalEffectPenalty`)

**Semantics:**  "No node in source cluster $C_S$ has a causal effect on any
node in target cluster $C_T$."

**Penalty:**

$$
\mathcal{P}_{\text{no\_clust}}(W) = \lambda
\sum_{s \in C_S} \sum_{t \in C_T} T_{t,s}^{\,2}
$$

**Satisfied when:** $|T_{t,s}| < \epsilon$ for all $s \in C_S,\; t \in C_T$.

**Effect:**  Identical to NoCausalEffectPenalty but defined over all
cross-cluster pairs.  This is more efficient than enumerating individual
pairs when the expert reasons about groups of variables.

---

### 2.2  Has Cluster Causal Effect (`HasClusterCausalEffectPenalty`)

**Semantics:**  "At least one node in $C_S$ has a causal effect on at least
one node in $C_T$."

This uses a **smooth witness function** rather than a simple sum, because
the claim is existential ("at least one pair"), not universal ("all pairs").

**Smooth witness:**

$$
w(\mathbf{v}) = \left(\frac{1}{|C_S| \cdot |C_T|}
\sum_{s \in C_S} \sum_{t \in C_T} |T_{t,s}|^{\,p} \right)^{1/p}
$$

with $p = 2$ (an $L^p$ pooling that is sensitive to the largest entry).

**Penalty:**

$$
\mathcal{P}_{\text{has\_clust}}(W) = \lambda \bigl[\tau - w(\mathbf{v})\bigr]_+^2
$$

**Satisfied when:** $w(\mathbf{v}) \geq \tau$.

**Effect:**  Encourages at least one strong causal path between the two
clusters.  The $L^p$ witness ensures that a single strong cross-cluster
effect suffices to satisfy the penalty.

---

## 3  Path-Through-Mediator Penalty

### 3.1  `PathThroughMediatorPenalty`

**Semantics:**  "There exists a directed path from source $x$ to target $y$
that passes through an ordered sequence of mediators
$v_1, v_2, \ldots, v_K$."

**Segment reachability:**

For each consecutive pair of waypoints $(a, b)$ in the chain
$x \to v_1 \to \cdots \to v_K \to y$, define the soft reachability:

$$
R^{(m, L)}_{a,b} = \sum_{\ell=m}^{L} \bigl(A^{\ell}\bigr)_{a,b}
$$

where $m$ and $L$ are the minimum and maximum segment lengths.  This sums
the number of directed paths of length $m$ through $L$ from $a$ to $b$,
weighted by edge strengths.

**Chain reachability (product of segments):**

$$
S(W) = R^{(m,L)}_{x, v_1} \;\cdot\;
\prod_{k=1}^{K-1} R^{(m,L)}_{v_k, v_{k+1}} \;\cdot\;
R^{(m,L)}_{v_K, y}
$$

The product ensures that **all** segments must have nonzero reachability —
if any segment is broken, the entire chain reachability is zero.

**Penalty:**

$$
\mathcal{P}_{\text{path}}(W) = \lambda \left(
\bigl[\tau - S(W)\bigr]_+^2
\;+\; \beta \cdot W_{x,y}^2 \cdot \mathbb{1}[\text{forbid\_direct}]
\right)
$$

where:

- $\tau$ is the reachability threshold (`path_tau`).
- $\beta$ is the direct-edge suppression weight (`direct_edge_beta`).
- $\mathbb{1}[\text{forbid\_direct}]$ is 1 when direct-edge suppression is
  active.

**Satisfied when:**
$S(W) \geq \tau$, **and** (if `forbid_direct_edge`) $|W_{x,y}| < \epsilon$.

**Effect:**  Jointly encourages a coherent multi-hop path through the
specified mediators.  The product formulation couples the gradients across
segments: the gradient on the $x \to v_1$ segment is scaled by the
reachability of downstream segments, so the optimizer focuses effort where
it matters most.

**Special cases:**

| Configuration | Resulting penalty |
|---|---|
| $K = 1$ mediator | $[\tau - R_{x,v} \cdot R_{v,y}]_+^2$ |
| $K = 0$ (no mediators) | Reduces to `HasCausalEffectPenalty` |
| `forbid_direct_edge = True` | Adds $\beta W_{x,y}^2$ suppression |
| `forbid_direct_edge = None` | Auto-detect from ground truth |

**Gradient coupling (key advantage over separate penalties):**

$$
\frac{\partial \mathcal{P}}{\partial W_{ij}} =
-2[\tau - S]_+ \left(
\frac{\partial R_{x,v_1}}{\partial W_{ij}} \cdot \prod_{k \geq 1} R_{v_k, \cdot}
+ R_{x,v_1} \cdot \frac{\partial}{\partial W_{ij}} \prod_{k \geq 1} R_{v_k, \cdot}
\right)
$$

Each segment's gradient is scaled by the reachability of all other
segments.  This means: if the $v_1 \to v_2$ segment is weak, the gradient
on the $x \to v_1$ segment is also weak (because there is no point
strengthening the first hop if the second hop is broken).  This produces
more coherent optimization than independent segment penalties.

---

## 4  Integrated-Gradients Penalty

### 4.1  `IntegratedGradientsPenalty`

**Semantics:**  "The total causal effect $T_{ij}$ should be close to a
specific target value $t_{ij}$."

**Penalty:**

$$
\mathcal{P}_{\text{IG}}(W) = \lambda \sum_{(i,j) \in \mathcal{P}}
\bigl(T_{ij} - t_{ij}\bigr)^2
$$

**Satisfied when:** $|T_{ij} - t_{ij}| < \epsilon$ for all
$(i,j) \in \mathcal{P}$.

**Effect:**  Pushes total causal effects toward specific target values.
This is the most prescriptive penalty — the expert is specifying not just
the existence or absence of an effect, but its precise magnitude.  Used
when the expert has quantitative knowledge about effect sizes.

---

## 5  Explanations

### 5.1  `Explanation`

**Semantics:**  A labelled edge with direction and sign, e.g.
"$X_3$ positively causes $X_7$" or "$X_5$ does not cause $X_2$".

**Fields:**

| Field | Meaning |
|---|---|
| `source` | Index of the cause variable |
| `target` | Index of the effect variable |
| `direction` | `"encourage"` or `"discourage"` |
| `weight` | Strength of the explanation (default 1.0) |

**How explanations become penalties:**

During `fit_with_explanations`, explanations are compiled into an
**explanation penalty matrix** $E \in \mathbb{R}^{d \times d}$:

$$
E_{ij} = \sum_{\text{explanations on } (i,j)}
\begin{cases}
+w_e & \text{if encourage} \\
-w_e & \text{if discourage}
\end{cases}
$$

This matrix modifies the DAGMA loss as an additive term that rewards or
penalises specific edges.  Explanations are softer than penalties: they
bias the optimizer but do not impose hard constraints.

---

## 6  Oracle Feedback Modes

The simulated expert compares the estimated graph against its internal
belief graph. For `OracleExpert`, that belief graph is the ground truth.
For `Expert` with `error_rate > 0`, the belief graph is a structurally
perturbed DAG whose off-diagonal adjacency differs from the ground truth
by the requested fraction, up to the nearest reachable DAG. The feedback
mode determines **which type** of penalties are emitted.

### 6.1  `"binary"` mode

Compares total causal effects pairwise.  For each reviewed pair $(i, j)$:

- If the expert's belief graph has a causal path $i \rightsquigarrow j$:
  emit `HasCausalEffectPenalty`.
- Otherwise: emit `NoCausalEffectPenalty`.

### 6.2  `"cluster"` mode

Groups variables into clusters and compares cross-cluster effects:

- If any node in $C_S$ affects any node in $C_T$ in the expert's belief graph:
  emit `HasClusterCausalEffectPenalty`.
- Otherwise: emit `NoClusterCausalEffectPenalty`.

### 6.3  `"path"` mode

Enumerates directed paths in the expert's belief graph and emits
`PathThroughMediatorPenalty` for paths that the estimated graph does not
yet satisfy.

**Candidate generation:**

1. Enumerate all simple directed paths of length
   $[\text{min\_path\_length},\; \text{max\_path\_length}]$ in the ground
  belief graph.
2. For each path, extract the ordered mediator sequence.
3. Filter: skip paths already reviewed (exact chain exclusion).
4. Check whether the estimated graph satisfies the chain reachability.
5. If not satisfied, emit a `PathThroughMediatorPenalty`.

**Direct-edge policy (`forbid_direct_edge`):**

| Setting | Behavior |
|---|---|
| `True` | Always suppress direct edge $x \to y$ |
| `False` | Never suppress |
| `None` | Suppress only if the belief graph lacks the direct edge $x \to y$ |

### 6.4  `"path+binary"` mode

Combines path mode with binary mode: emits both path-through-mediator
penalties and edge-level has/no-causal-effect penalties.

---

## 7  Penalty Selection & Scheduling

### 7.1  Satisfaction filtering

Before injection, each penalty is checked against the current graph:

$$
\text{is\_satisfied}(p, W) =
\begin{cases}
\text{True} & \text{if the penalty's constraint is met} \\
\text{False} & \text{otherwise}
\end{cases}
$$

Only **unsatisfied** penalties (plus all new-round penalties) are passed
to the optimizer.  This focuses optimization budget on constraints that
still need work.

### 7.2  Sliding window

After filtering, an optional window cap keeps only the most recent $N$
penalties.  This bounds the total penalty mass but can cause forgetting
if old penalties are dropped.

### 7.3  Penalty normalization

When enabled, the total penalty contribution is divided by the number of
active penalties:

$$
\mathcal{P}_{\text{total}}(W) =
\frac{1}{|\mathcal{A}|} \sum_{p \in \mathcal{A}} \mathcal{P}_p(W)
$$

This keeps the penalty-to-data-likelihood ratio stable as more feedback
accumulates.

### 7.4  Temporal decay (planned)

Penalties added at round $r$, evaluated at round $t$:

$$
\lambda_r^{(t)} = \lambda_0 \cdot \gamma^{(t-r)}
$$

New penalties get full weight; old ones decay exponentially but are never
fully dropped.  This balances focus on new feedback with retention of old
constraints.

### 7.5  Experience replay (planned)

Half the active window is reserved for the newest penalties; the other half
is randomly sampled from older penalties.  This prevents systematic
forgetting while keeping the optimizer focused.