"""
Redraw the three schematic figures so their annotations match the revised analysis.

The versions carried over from v1 still stated n=249 learners, n=29 VR participants and
R^2 = 0.9870-0.9882, all of which the revision corrects. Annotations were updated again
for the second revision so that every number shown is the primary leave-one-classroom-out
or participant-held-out estimate reported in the manuscript, rather than the random-fold
values an earlier draft carried. Redrawing them here keeps the figures and the text
consistent and makes them reproducible: these three files, and no others, are the
schematics the manuscript compiles.

Layout works in inches so that box heights follow from the font metrics and nothing
overflows regardless of figure aspect ratio.
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from common import FIGS

BLUE, TEAL, PURP = "#2471a3", "#148f77", "#6c3483"
GREEN, ORANGE, RED = "#1e8449", "#d68910", "#c0392b"
GREY, YELL = "#5d6d7e", "#b08d0b"

TFS, BFS = 7.6, 6.6           # title / body font size in points
PAD = 0.09                    # inches of padding inside a box
LINE = 0.135                  # inches per body line
TITLE_H = 0.20                # inches for the title line


def box_height(lines):
    return 2 * PAD + TITLE_H + LINE * len(lines)


def box(ax, x, y, w, lines, title, color):
    """(x, y) is the top-left corner, in inches."""
    h = box_height(lines)
    ax.add_patch(FancyBboxPatch((x, y - h), w, h,
                                boxstyle="round,pad=0.02,rounding_size=0.06",
                                linewidth=0, facecolor=color, alpha=0.93))
    ax.text(x + w / 2, y - PAD - TITLE_H * 0.72, title, ha="center", va="center",
            fontsize=TFS, fontweight="bold", color="white")
    for i, ln in enumerate(lines):
        ax.text(x + w / 2, y - PAD - TITLE_H - LINE * (i + 0.55), ln,
                ha="center", va="center", fontsize=BFS, color="white")
    return h


def arrow(ax, p, q, color="#34495e", ls="-", lw=1.1, rad=0.0):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=9,
                                 color=color, linestyle=ls, linewidth=lw,
                                 connectionstyle=f"arc3,rad={rad}",
                                 shrinkA=2, shrinkB=2))


def canvas(w, h):
    fig, ax = plt.subplots(figsize=(w, h))
    ax.set_xlim(0, w); ax.set_ylim(0, h); ax.axis("off")
    fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
    return fig, ax


def save(fig, name):
    p = os.path.join(FIGS, name)
    fig.savefig(p, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"[wrote] {p}")


def column(ax, x, y_top, w, blocks, gap=0.24):
    """Stack blocks downward from y_top, joining consecutive ones with an arrow."""
    y = y_top
    spans = []
    for title, lines, col in blocks:
        h = box(ax, x, y, w, lines, title, col)
        spans.append((y, y - h))
        y = y - h - gap
    for (t0, b0), (t1, _) in zip(spans, spans[1:]):
        arrow(ax, (x + w / 2, b0), (x + w / 2, t1))
    return spans


# --------------------------------------------------------------------------- #
def setup_diagram():
    W, H = 11.0, 5.6
    fig, ax = canvas(W, H)
    ax.text(2.6, H - 0.22, "(a)  AR socio-emotional learning (ARETE Pilot-3)",
            ha="center", fontsize=8.6, fontweight="bold")
    ax.text(8.2, H - 0.22, "(b)  VR motor-skill training (FAST)",
            ha="center", fontsize=8.6, fontweight="bold")

    w = 2.3
    ar = [
        ("Learners", ["125 in the release", "89 with complete", "pre and post tests"], BLUE),
        ("Instruments", ["93 pre-test items", "ESQ, SEQ, CCS,", "OBQ, SDQ"], TEAL),
        ("Recorded action", ["PBIS-AR condition", "54 AR / 35 non-AR of 89",
                             "no per-prompt log"], PURP),
        ("Contextual bandit", ["random forest, 300 trees", "leakage-free features",
                               "$R^2$ = 0.29 pooled, 0.0 per class"], GREEN),
    ]
    spans_a = column(ax, 0.35, H - 0.55, w, ar)

    box(ax, 3.05, H - 1.45, w, ["explain, screen,", "override, log",
                                "400-case benchmark"], "Supervision layer", ORANGE)
    box(ax, 3.05, H - 3.35, w, ["growth mindset /", "teamwork /", "perseverance"],
        "Delivered prompt", RED)
    arrow(ax, (0.35 + w, spans_a[3][0] - 0.35), (3.05, H - 2.0), rad=0.22)
    arrow(ax, (3.05 + w / 2, H - 1.45 - box_height(["a", "b", "c"])), (3.05 + w / 2, H - 3.35))

    vr = [
        ("Participants", ["109 participants", "217 BuildA / BuildB", "sessions"], BLUE),
        ("Tracking", ["6-DoF head and hands", "90 Hz, Butterworth 10 Hz",
                      "48,115 one-second windows"], TEAL),
        ("Recorded action", ["none: no guidance cue", "was ever administered",
                             "effects are simulated"], PURP),
        ("MPC controller", ["H = 8 s, $\\gamma$ = 0.99", "transition $R^2$ = 0.13",
                            "47,898 real transitions"], GREEN),
    ]
    spans_b = column(ax, 5.95, H - 0.55, w, vr)

    box(ax, 8.65, H - 1.45, w, ["explain, screen,", "override, log",
                                "sens 0.38 / FPR 0.085"], "Supervision layer", ORANGE)
    box(ax, 8.65, H - 3.35, w, ["hint / slow down /", "stabilise / micro-break",
                                "or nothing"], "Delivered cue", RED)
    arrow(ax, (5.95 + w, spans_b[3][0] - 0.35), (8.65, H - 2.0), rad=0.22)
    arrow(ax, (8.65 + w / 2, H - 1.45 - box_height(["a", "b", "c"])), (8.65 + w / 2, H - 3.35))

    ax.plot([5.6, 5.6], [0.5, H - 0.42], color="#bdc3c7", lw=0.9, ls=":")
    ax.text(W / 2, 0.22,
            "Sample sizes and accuracies are those of the revised analysis. The AR release "
            "logs one binary condition; FAST logs no interventions at all.",
            ha="center", fontsize=7.0, style="italic", color="#566573")
    save(fig, "system_setup_diagram.png")


# --------------------------------------------------------------------------- #
def pipeline_diagram():
    W, H = 11.0, 2.4
    fig, ax = canvas(W, H)
    stages = [
        ("Raw records", ["ARETE questionnaires", "FAST 6-DoF at 90 Hz"], BLUE),
        ("Preprocessing", ["fold-wise imputation", "filtering, 1-s windows"], TEAL),
        ("Features", ["93 pre-test items", "6 kinematic signals"], PURP),
        ("Shared $\\mathcal{D}$", ["$(s_t,a_t,r_t,s_{t+1})$", "across both domains"], GREEN),
        ("Policy", ["AR contextual bandit", "VR model-predictive control"], ORANGE),
        ("Supervision", ["explain, screen, override", "write the audit log"], YELL),
        ("Delivery", ["prompt or cue,", "with its rationale"], GREY),
    ]
    n = len(stages)
    w = 1.32
    gap = (W - 0.5 - n * w) / (n - 1)
    y_top = H - 0.45
    for i, (title, lines, col) in enumerate(stages):
        x = 0.25 + i * (w + gap)
        h = box(ax, x, y_top, w, lines, title, col)
        if i < n - 1:
            arrow(ax, (x + w, y_top - h / 2), (x + w + gap, y_top - h / 2))
    ax.text(W / 2, 0.28,
            "The first three stages are domain specific. Everything from the shared "
            "representation onward is common to both branches.",
            ha="center", fontsize=7.0, style="italic", color="#566573")
    save(fig, "data_collection_pipeline.png")


# --------------------------------------------------------------------------- #
def architecture_diagram():
    W, H = 11.5, 5.15
    fig, ax = canvas(W, H)
    cols = [0.30, 2.55, 4.80, 7.15, 9.50]
    w = 1.85
    for x, hd in zip(cols, ["Raw input", "State encoding", "Policy learning",
                            "Supervision layer", "Delivery and audit"]):
        ax.text(x + w / 2, H - 0.22, hd, ha="center", fontsize=8.4,
                fontweight="bold", color="#2c3e50")

    top = H - 0.55
    h1 = box(ax, cols[0], top, w, ["89 learners, 8 classes", "pre and post tests"],
             "ARETE Pilot-3", BLUE)
    h2 = box(ax, cols[0], top - 2.55, w, ["109 participants", "217 sessions"],
             "FAST VR", BLUE)
    box(ax, cols[1], top, w, ["pre-test items only", "leakage guard applied"],
        "AR encoder", TEAL)
    box(ax, cols[1], top - 2.55, w, ["6 kinematic signals", "z-scored per session"],
        "VR encoder", TEAL)

    hb = box(ax, cols[2], top, w, ["random forest, 300 trees", "greedy over 3 targets"],
             "Contextual bandit", GREEN)
    box(ax, cols[2], top - hb - 0.22, w, ["$R^2$ = 0.29 pooled post-test", "$R^2$ = $-$0.01 for gain"],
        "Reward model", GREEN)
    ht = box(ax, cols[2], top - 2.55, w, ["47,898 transitions", "$R^2$ = 0.13 held out"],
             "Transition model", PURP)
    box(ax, cols[2], top - 2.55 - ht - 0.22, w, ["H = 8 s, 96 candidates",
                                                 "uncertainty penalty"], "MPC planner", PURP)

    hs = box_height(["a", "b"])
    ys = [top, top - (hs + 0.22), top - 2 * (hs + 0.22), top - 3 * (hs + 0.22)]
    box(ax, cols[3], ys[0], w, ["zero-shot, temperature 0", "3 repeated runs"],
        "Explanation", ORANGE)
    box(ax, cols[3], ys[1], w, ["5 rules on real signals", "sens 0.38, FPR 0.085"],
        "Safety screen", YELL)
    box(ax, cols[3], ys[2], w, ["precision 0.82 balanced,", "0.33 at deployment"],
        "Override", RED)
    box(ax, cols[3], ys[3], w, ["action, trigger,", "replacement, reason"],
        "Rationale log", GREY)
    for a, b in zip(ys, ys[1:]):
        arrow(ax, (cols[3] + w / 2, a - hs), (cols[3] + w / 2, b))

    box(ax, cols[4], top - 0.35, w, ["one-sentence prompt", "or guidance cue"],
        "Learner", RED)
    box(ax, cols[4], top - 2.90, w, ["audit trail of every", "proposal and override"],
        "Teacher", GREY)

    arrow(ax, (cols[0] + w, top - h1 / 2), (cols[1], top - h1 / 2))
    arrow(ax, (cols[0] + w, top - 2.55 - h2 / 2), (cols[1], top - 2.55 - h2 / 2))
    arrow(ax, (cols[1] + w, top - h1 / 2), (cols[2], top - hb / 2))
    arrow(ax, (cols[1] + w, top - 2.55 - h2 / 2), (cols[2], top - 2.55 - ht / 2))
    arrow(ax, (cols[2] + w, top - hb - 0.9), (cols[3], ys[0] - hs / 2), rad=0.08)
    arrow(ax, (cols[2] + w, top - 2.55 - ht - 0.9), (cols[3], ys[1] - hs / 2), rad=-0.08)
    arrow(ax, (cols[3] + w, ys[2] - hs / 2), (cols[4], top - 0.35 - hs / 2), rad=0.10)
    arrow(ax, (cols[3] + w, ys[3] - hs / 2), (cols[4], top - 2.90 - hs / 2), rad=-0.10)

    arrow(ax, (cols[2] + w, top - hb - 0.55), (cols[4], top - 0.55 - hs),
          color=RED, ls=(0, (4, 3)), lw=1.1, rad=-0.30)
    ax.text(W / 2, 0.14,
            "The dashed red path is the RL-only ablation: actions reach the learner "
            "without screening, override or logging.",
            ha="center", fontsize=7.0, style="italic", color=RED)
    save(fig, "architecture.png")


if __name__ == "__main__":
    setup_diagram()
    pipeline_diagram()
    architecture_diagram()
