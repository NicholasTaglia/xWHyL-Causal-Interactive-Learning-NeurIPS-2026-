"""Plotting utilities for causal explanatory learning experiments."""

from __future__ import annotations

import os
from typing import List, Optional

import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np


# ---------------------------------------------------------------------------
# Causal graph visualisation
# ---------------------------------------------------------------------------

def plot_causal_graph(
    estimated: np.ndarray,
    ground_truth: Optional[np.ndarray] = None,
    column_names: Optional[List[str]] = None,
    title: str = "",
    save_path: Optional[str] = None,
    show: bool = False,
) -> None:
    """Plot a causal graph as a directed network diagram.

    Edges are colour-coded when a ground truth is provided:

    * **green** -- true positive (correctly recovered edge)
    * **red** -- false positive (spurious edge)
    * **grey dashed** -- false negative (missing edge, shown for reference)

    Parameters
    ----------
    estimated : np.ndarray
        Binary adjacency matrix of the estimated graph.
    ground_truth : np.ndarray, optional
        Binary adjacency matrix of the true graph. When provided, edges
        are colour-coded by correctness.
    column_names : list of str, optional
        Node labels. Defaults to ``X0, X1, ...``.
    title : str
        Plot title.
    save_path : str, optional
        If provided, saves the figure to this path.
    show : bool
        If ``True``, calls ``plt.show()``.
    """
    try:
        import networkx as nx
    except ImportError:
        print("[plot_causal_graph] networkx is required for graph plotting.")
        return

    d = estimated.shape[0]
    if column_names is None:
        column_names = [f"X{i}" for i in range(d)]

    est_bin = (estimated != 0).astype(int)
    gt_bin = (ground_truth != 0).astype(int) if ground_truth is not None else None

    G = nx.DiGraph()
    G.add_nodes_from(range(d))

    # Classify edges
    tp_edges = []
    fp_edges = []
    fn_edges = []

    for i in range(d):
        for j in range(d):
            if est_bin[i, j]:
                if gt_bin is not None and gt_bin[i, j]:
                    tp_edges.append((i, j))
                elif gt_bin is not None:
                    fp_edges.append((i, j))
                else:
                    tp_edges.append((i, j))  # no GT -> all edges neutral
            elif gt_bin is not None and gt_bin[i, j]:
                fn_edges.append((i, j))

    G.add_edges_from(tp_edges + fp_edges)

    # Also add FN edges to a separate graph for drawing dashed
    G_fn = nx.DiGraph()
    G_fn.add_nodes_from(range(d))
    G_fn.add_edges_from(fn_edges)

    # Layout
    try:
        pos = nx.nx_agraph.graphviz_layout(G, prog="dot")
    except Exception:
        try:
            pos = nx.planar_layout(G)
        except Exception:
            pos = nx.spring_layout(G, seed=42, k=2.0)

    fig, ax = plt.subplots(1, 1, figsize=(8, 6))

    # Draw nodes
    nx.draw_networkx_nodes(
        G, pos, ax=ax,
        node_color="lightsteelblue",
        node_size=700,
        edgecolors="black",
        linewidths=1.2,
    )
    labels = {i: column_names[i] for i in range(d)}
    nx.draw_networkx_labels(G, pos, labels, ax=ax, font_size=9, font_weight="bold")

    # Draw TP edges (green)
    if tp_edges:
        nx.draw_networkx_edges(
            G, pos, edgelist=tp_edges, ax=ax,
            edge_color="#2ca02c",  # green
            width=1.8,
            arrows=True, arrowsize=18,
            connectionstyle="arc3,rad=0.1",
        )

    # Draw FP edges (red)
    if fp_edges:
        nx.draw_networkx_edges(
            G, pos, edgelist=fp_edges, ax=ax,
            edge_color="#d62728",  # red
            width=1.8,
            arrows=True, arrowsize=18,
            connectionstyle="arc3,rad=0.1",
        )

    # Draw FN edges (grey dashed)
    if fn_edges:
        nx.draw_networkx_edges(
            G_fn, pos, edgelist=fn_edges, ax=ax,
            edge_color="#999999",
            width=1.2,
            style="dashed",
            arrows=True, arrowsize=14,
            connectionstyle="arc3,rad=0.1",
            alpha=0.6,
        )

    # Legend
    from matplotlib.lines import Line2D
    legend_elements = []
    if gt_bin is not None:
        if tp_edges:
            legend_elements.append(
                Line2D([0], [0], color="#2ca02c", lw=2, label=f"TP ({len(tp_edges)})"))
        if fp_edges:
            legend_elements.append(
                Line2D([0], [0], color="#d62728", lw=2, label=f"FP ({len(fp_edges)})"))
        if fn_edges:
            legend_elements.append(
                Line2D([0], [0], color="#999999", lw=1.5, linestyle="--",
                       label=f"FN ({len(fn_edges)})"))
    if legend_elements:
        ax.legend(handles=legend_elements, loc="upper left", fontsize=9)

    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.axis("off")
    fig.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"[plot] Saved graph plot to {save_path}")

    if show:
        plt.show()

    plt.close(fig)


# ---------------------------------------------------------------------------
# Loss history plot
# ---------------------------------------------------------------------------


def plot_loss_history(
    loss_history: List[dict],
    save_path: Optional[str] = None,
    show: bool = False,
) -> None:
    """Create a multi-panel line plot of DAGMA loss terms across training.

    Parameters
    ----------
    loss_history : list of dict
        Each dict must have at least the keys ``iter``, ``phase``, and one or
        more of: ``obj``, ``score``, ``h``, ``l1``, ``penalty``, ``mu``.
        Typically obtained from ``DAGMA.loss_history`` after a full experiment.
    save_path : str, optional
        If provided, the figure is saved to this path (PNG).
    show : bool, optional
        If ``True``, ``plt.show()`` is called.
    """
    if not loss_history:
        print("[plot_loss_history] No loss history to plot.")
        return

    # --- Assign a sequential x-axis index to each checkpoint -----------------
    iters = list(range(len(loss_history)))

    # --- Determine phase boundaries for vertical lines / shading -------------
    phases = [rec.get("phase", "unknown") for rec in loss_history]
    unique_phases: list[str] = []
    phase_boundaries: list[int] = []  # first index of each new phase
    for i, p in enumerate(phases):
        if not unique_phases or p != unique_phases[-1]:
            unique_phases.append(p)
            phase_boundaries.append(i)

    # --- Extract series ------------------------------------------------------
    def _series(key: str):
        return [rec.get(key, np.nan) for rec in loss_history]

    panels = [
        ("Objective (obj)", "obj", "tab:blue"),
        ("Data score", "score", "tab:orange"),
        ("Acyclicity (h)", "h", "tab:red"),
        ("L1 penalty", "l1", "tab:green"),
        ("Expert penalty", "penalty", "tab:purple"),
        ("mu", "mu", "tab:brown"),
    ]

    # Filter out panels where all values are NaN or missing
    panels = [
        (title, key, color) for title, key, color in panels
        if not all(np.isnan(v) for v in _series(key))
    ]

    n_panels = len(panels)
    if n_panels == 0:
        print("[plot_loss_history] No plottable series found.")
        return

    fig, axes = plt.subplots(
        n_panels, 1, figsize=(10, 2.6 * n_panels), sharex=True,
    )
    if n_panels == 1:
        axes = [axes]

    # Phase colour palette (light pastel backgrounds)
    phase_colors = [
        "#e8f4fd",  # light blue
        "#fdf2e8",  # light orange
        "#e8fde8",  # light green
        "#fde8f4",  # light pink
        "#f4e8fd",  # light purple
        "#fdfde8",  # light yellow
    ]

    for ax_idx, (title, key, line_color) in enumerate(panels):
        ax = axes[ax_idx]
        y = _series(key)

        # Draw phase background bands
        for p_idx, p_start in enumerate(phase_boundaries):
            p_end = (
                phase_boundaries[p_idx + 1]
                if p_idx + 1 < len(phase_boundaries)
                else len(iters)
            )
            bg_color = phase_colors[p_idx % len(phase_colors)]
            ax.axvspan(p_start - 0.5, p_end - 0.5, alpha=0.5, color=bg_color)
            # Label the phase at the top of the first panel only
            if ax_idx == 0:
                mid = (p_start + p_end) / 2 - 0.5
                ax.text(
                    mid, 1.02, unique_phases[p_idx],
                    transform=ax.get_xaxis_transform(),
                    ha="center", va="bottom", fontsize=8, fontstyle="italic",
                )

        ax.plot(iters, y, color=line_color, linewidth=1.2)
        ax.set_ylabel(title, fontsize=9)
        ax.tick_params(labelsize=8)
        ax.yaxis.set_major_formatter(ticker.FormatStrFormatter("%.2e"))
        ax.grid(True, alpha=0.3)

        # Use log scale for h and mu if values span multiple orders of magnitude
        finite_y = [v for v in y if np.isfinite(v) and v > 0]
        if finite_y and key in ("h", "mu", "obj", "score"):
            if max(finite_y) / (min(finite_y) + 1e-30) > 100:
                ax.set_yscale("log")
                ax.yaxis.set_major_formatter(ticker.LogFormatterSciNotation())

    axes[-1].set_xlabel("Checkpoint index", fontsize=9)

    fig.suptitle("DAGMA Loss History", fontsize=12, fontweight="bold", y=1.0)
    fig.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"[plot] Saved loss history plot to {save_path}")

    if show:
        plt.show()

    plt.close(fig)


# ---------------------------------------------------------------------------
# Causal graph with expert feedback panel
# ---------------------------------------------------------------------------

def plot_causal_graph_with_feedback(
    estimated: np.ndarray,
    ground_truth: Optional[np.ndarray] = None,
    feedback_descriptions: Optional[List[str]] = None,
    column_names: Optional[List[str]] = None,
    title: str = "",
    save_path: Optional[str] = None,
    show: bool = False,
) -> None:
    """Plot a causal graph with a text panel listing cumulative expert feedback.

    The left side shows the graph (identical to :func:`plot_causal_graph`),
    and the right side lists every expert feedback item received up to
    and including the current round.

    Parameters
    ----------
    estimated : np.ndarray
        Binary adjacency matrix of the estimated graph.
    ground_truth : np.ndarray, optional
        Binary adjacency matrix of the true graph.
    feedback_descriptions : list of str, optional
        Human-readable expert feedback strings (cumulative).
    column_names : list of str, optional
        Node labels.
    title : str
        Plot title.
    save_path : str, optional
        If provided, saves the figure to this path.
    show : bool
        If ``True``, calls ``plt.show()``.
    """
    try:
        import networkx as nx
    except ImportError:
        print("[plot_causal_graph_with_feedback] networkx is required.")
        return

    if feedback_descriptions is None:
        feedback_descriptions = []

    d = estimated.shape[0]
    if column_names is None:
        column_names = [f"X{i}" for i in range(d)]

    est_bin = (estimated != 0).astype(int)
    gt_bin = (ground_truth != 0).astype(int) if ground_truth is not None else None

    G = nx.DiGraph()
    G.add_nodes_from(range(d))

    # Classify edges
    tp_edges, fp_edges, fn_edges = [], [], []
    for i in range(d):
        for j in range(d):
            if est_bin[i, j]:
                if gt_bin is not None and gt_bin[i, j]:
                    tp_edges.append((i, j))
                elif gt_bin is not None:
                    fp_edges.append((i, j))
                else:
                    tp_edges.append((i, j))
            elif gt_bin is not None and gt_bin[i, j]:
                fn_edges.append((i, j))

    G.add_edges_from(tp_edges + fp_edges)

    G_fn = nx.DiGraph()
    G_fn.add_nodes_from(range(d))
    G_fn.add_edges_from(fn_edges)

    # Layout
    try:
        pos = nx.nx_agraph.graphviz_layout(G, prog="dot")
    except Exception:
        try:
            pos = nx.planar_layout(G)
        except Exception:
            pos = nx.spring_layout(G, seed=42, k=2.0)

    # --- Figure with two panels: graph (left) + feedback text (right) ---
    fig, (ax_graph, ax_text) = plt.subplots(
        1, 2, figsize=(15, 7),
        gridspec_kw={"width_ratios": [3, 2]},
    )

    # ---- Left panel: graph ----
    nx.draw_networkx_nodes(
        G, pos, ax=ax_graph,
        node_color="lightsteelblue", node_size=700,
        edgecolors="black", linewidths=1.2,
    )
    labels = {i: column_names[i] for i in range(d)}
    nx.draw_networkx_labels(G, pos, labels, ax=ax_graph,
                            font_size=9, font_weight="bold")

    if tp_edges:
        nx.draw_networkx_edges(
            G, pos, edgelist=tp_edges, ax=ax_graph,
            edge_color="#2ca02c", width=1.8,
            arrows=True, arrowsize=18,
            connectionstyle="arc3,rad=0.1",
        )
    if fp_edges:
        nx.draw_networkx_edges(
            G, pos, edgelist=fp_edges, ax=ax_graph,
            edge_color="#d62728", width=1.8,
            arrows=True, arrowsize=18,
            connectionstyle="arc3,rad=0.1",
        )
    if fn_edges:
        nx.draw_networkx_edges(
            G_fn, pos, edgelist=fn_edges, ax=ax_graph,
            edge_color="#999999", width=1.2, style="dashed",
            arrows=True, arrowsize=14,
            connectionstyle="arc3,rad=0.1", alpha=0.6,
        )

    # Legend
    from matplotlib.lines import Line2D
    legend_elements = []
    if gt_bin is not None:
        if tp_edges:
            legend_elements.append(
                Line2D([0], [0], color="#2ca02c", lw=2,
                       label=f"TP ({len(tp_edges)})"))
        if fp_edges:
            legend_elements.append(
                Line2D([0], [0], color="#d62728", lw=2,
                       label=f"FP ({len(fp_edges)})"))
        if fn_edges:
            legend_elements.append(
                Line2D([0], [0], color="#999999", lw=1.5, linestyle="--",
                       label=f"FN ({len(fn_edges)})"))
    if legend_elements:
        ax_graph.legend(handles=legend_elements, loc="upper left", fontsize=9)

    ax_graph.set_title(title, fontsize=12, fontweight="bold")
    ax_graph.axis("off")

    # ---- Right panel: expert feedback text ----
    ax_text.axis("off")
    ax_text.set_title("Expert Feedback (cumulative)", fontsize=11,
                      fontweight="bold", loc="left")

    if feedback_descriptions:
        # Build numbered list; wrap long lines
        import textwrap
        lines = []
        for idx, desc in enumerate(feedback_descriptions, 1):
            wrapped = textwrap.fill(desc, width=55,
                                    initial_indent=f"{idx}. ",
                                    subsequent_indent="   ")
            lines.append(wrapped)
        text_block = "\n".join(lines)

        # Adaptive font size based on number of items
        n = len(feedback_descriptions)
        fontsize = max(6.5, min(9.5, 9.5 - 0.15 * (n - 5)))

        ax_text.text(
            0.02, 0.96, text_block,
            transform=ax_text.transAxes,
            fontsize=fontsize, fontfamily="monospace",
            verticalalignment="top", horizontalalignment="left",
            linespacing=1.4,
            bbox=dict(boxstyle="round,pad=0.4", facecolor="#f7f7f7",
                      edgecolor="#cccccc", alpha=0.9),
        )
    else:
        ax_text.text(
            0.5, 0.5, "(no expert feedback)",
            transform=ax_text.transAxes,
            fontsize=10, ha="center", va="center", color="#999999",
        )

    fig.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"[plot] Saved annotated graph plot to {save_path}")

    if show:
        plt.show()

    plt.close(fig)