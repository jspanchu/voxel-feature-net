"""
Result figures and tables of a trained net on the AhmedML test splits.

    iou      per-run and pooled IoU of the net and the baseline against the
             native-mesh labels, one figure per split (the JSONs written by
             voxel-feature-net-evaluate --baseline)
    views    a grid of the baseline, net, truth and net-uncertainty renders,
             one row per view, close-up and whole domain, per run (the PNGs
             written by voxel-feature-net-infer)
    timing   mean per-stage time and peak memory of each method (the logs
             written by time_methods.sh)

Needs matplotlib, which is not a declared dependency of the project: it is
installed with vtk.

Usage:
    python src/voxel_feature_net/scripts/ahmedml/results.py iou \\
        --eval runs/hp_b8_w1_s250 --fig figures
    python src/voxel_feature_net/scripts/ahmedml/results.py views \\
        --runs 492 463 186 318 --renders out --fig figures
    python src/voxel_feature_net/scripts/ahmedml/results.py timing \\
        --logs out/timing
"""

import argparse
import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import Patch
from PIL import Image

SPLITS_CSV = Path("configs/splits/ahmedml_v1.csv")
NET, BASE = "#257de0", "#8a8a8a"
SURFACE, INK, INK2, GRID = "#fcfcfa", "#1f1f1f", "#5c5c5c", "#e6e6e6"
SPLIT_TITLES = {
    "test_interp": "Interpolation test",
    "test_extrap": "Extrapolation test",
}
# column: (method, title, file suffix) of the renders
VIEW_COLUMNS = (
    ("baseline", "baseline (rules on grid gradients)", ""),
    ("net", "net", ""),
    ("labels", "truth (rules on native mesh)", ""),
    ("net", "net uncertainty", "_uncertainty"),
)
# colours of configs/render_default.yaml
LEGEND = (
    ((0.40, 0.10, 0.55), "vortex"),
    ((0.95, 0.75, 0.20), "shear layer"),
    ((0.85, 0.45, 0.00), "uncertainty (entropy)"),
)
STAMP = re.compile(r"^\[\s*([\d.]+)s, peak RSS ([\d.]+) GB\] (.*)")


def fig_iou(eval_dir, split, fig_dir, splits_csv=SPLITS_CSV):
    """Plot each run's IoU of the net and the baseline against slant angle.

    One panel per class; a stem joins a run's two scores, and a horizontal
    line marks each method's IoU pooled over the split. Writes
    ``iou_<split>.png``.

    Parameters
    ----------
    eval_dir : str or pathlib.Path
        The run folder holding ``eval_<split>/run<N>.json`` and
        ``eval_<split>/split.json``.
    split : str
        The split name, such as ``test_interp``.
    fig_dir : str or pathlib.Path
        The folder the figure is written to.
    splits_csv : str or pathlib.Path, optional
        The split assignment, which gives each run's slant angle.

    Returns
    -------
    pathlib.Path
        The written figure.
    """
    ev = Path(eval_dir) / f"eval_{split}"
    slant = pd.read_csv(splits_csv).set_index("run")["slant"]
    runs = [json.loads(p.read_text()) for p in ev.glob("run*.json")]
    pooled = json.loads((ev / "split.json").read_text())
    fig, axes = plt.subplots(2, 1, figsize=(9, 6.4), sharex=True)
    fig.patch.set_facecolor(SURFACE)
    for ax, (cls, name) in zip(
        axes, (("vortex", "vortex"), ("shear_layer", "shear layer"))
    ):
        ax.set_facecolor(SURFACE)
        x = [slant[r["run"]] for r in runs]
        yn = [r["net"]["all"][cls]["iou"] for r in runs]
        yb = [r["baseline"]["all"][cls]["iou"] for r in runs]
        # a thin stem per run shows that run's gain
        ax.vlines(x, yb, yn, color=GRID, lw=1.5, zorder=1)
        ax.scatter(
            x,
            yb,
            s=34,
            marker="s",
            facecolor=SURFACE,
            edgecolor=BASE,
            lw=1.5,
            zorder=2,
            label="baseline",
        )
        ax.scatter(
            x,
            yn,
            s=40,
            color=NET,
            edgecolor=SURFACE,
            lw=1,
            zorder=3,
            label="net",
        )
        for who, c, ls in (("net", NET, "-"), ("baseline", BASE, "--")):
            v = pooled[who]["all"][cls]["iou"]
            ax.axhline(v, color=c, lw=1.2, ls=ls, zorder=0)
            ax.annotate(
                f"pooled {who} {v:.3f}",
                (1.005, v),
                xycoords=("axes fraction", "data"),
                va="center",
                fontsize=9,
                color=INK,
            )
        ax.set_ylabel(f"{name} IoU", color=INK)
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color(INK2)
        ax.tick_params(colors=INK2)
    axes[0].legend(loc="upper left", bbox_to_anchor=(1.0, 1.0), frameon=False)
    axes[1].set_xlabel("slant angle [deg]", color=INK)
    fig.suptitle(
        f"{SPLIT_TITLES.get(split, split)}: IoU against the native-mesh "
        f"labels ({len(runs)} runs)",
        color=INK,
    )
    fig.tight_layout()
    fig.subplots_adjust(right=0.8)
    out = Path(fig_dir) / f"iou_{split}.png"
    fig.savefig(out, dpi=150, facecolor=SURFACE)
    plt.close(fig)
    return out


def fig_views(run, title, render_dir, fig_dir, domain):
    """Lay out one run's renders as a grid of views by method.

    Rows are the side, top and rear views; columns are the baseline, the
    net, the truth and the net's uncertainty. Writes
    ``views_run<run>[_domain].png``.

    Parameters
    ----------
    run : int
        The run number; the renders are ``run<run>_<method>_<view>*.png``.
    title : str
        The figure title.
    render_dir : str or pathlib.Path
        The folder holding the renders of voxel-feature-net-infer.
    fig_dir : str or pathlib.Path
        The folder the figure is written to.
    domain : bool
        True lays out the whole-domain renders, False the close-ups.

    Returns
    -------
    pathlib.Path
        The written figure.
    """
    tag = "_domain" if domain else ""
    fig, axes = plt.subplots(3, 4, figsize=(16, 6.6))
    fig.patch.set_facecolor(SURFACE)
    for i, view in enumerate(("side", "top", "rear")):
        for j, (m, name, suf) in enumerate(VIEW_COLUMNS):
            ax = axes[i, j]
            img = Path(render_dir) / f"run{run}_{m}_{view}{tag}{suf}.png"
            ax.imshow(Image.open(img))
            ax.set_xticks([])
            ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
            if i == 0:
                ax.set_title(name, color=INK, fontsize=11)
            if j == 0:
                ax.set_ylabel(view, color=INK, fontsize=11)
    fig.legend(
        handles=[Patch(color=c, label=n) for c, n in LEGEND],
        loc="lower center",
        ncol=3,
        frameon=False,
    )
    fig.suptitle(
        f"{title} ({'whole domain' if domain else 'close-up'})", color=INK
    )
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    out = Path(fig_dir) / f"views_run{run}{tag}.png"
    fig.savefig(out, dpi=110, facecolor=SURFACE)
    plt.close(fig)
    return out


def timing_table(log_dir):
    """Read the per-stage times of every timed run from its infer logs.

    Parameters
    ----------
    log_dir : str or pathlib.Path
        The folder of ``run<N>_<method>.log`` files written by
        time_methods.sh.

    Returns
    -------
    pandas.DataFrame
        One row per finished log: ``method``, ``run``, and the seconds to
        ``read`` the mesh, to compute the ``features`` on the grid, to
        ``classify`` them, the total ``to_classes``, and the peak ``rss`` in
        GB.
    """
    rows = []
    for log in Path(log_dir).glob("run*_*.log"):
        match = re.match(r"run(\d+)_(\w+)\.log", log.name)
        if match is None:
            continue
        run, method = match.groups()
        st = {}
        for line in log.read_text().splitlines():
            if m := STAMP.match(line):
                key = m[3].split(":")[0].split(" on ")[0].split(";")[0]
                st[key], st["rss"] = float(m[1]), float(m[2])
        if not any(k.startswith("rendered") for k in st):
            continue  # unfinished or failed run
        read = next(v for k, v in st.items() if k.startswith("read "))
        feat = st.get(
            "grid features",
            st.get("native-mesh vortex identification criteria"),
        )
        done = st.get("probabilities", st.get("rules applied"))
        rows.append(
            {
                "method": method,
                "run": int(run),
                "read": read,
                "features": feat - read,
                "classify": done - feat,
                "to_classes": done,
                "rss": st["rss"],
            }
        )
    return pd.DataFrame(rows)


def main(argv=None):
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("what", choices=("iou", "views", "timing"))
    ap.add_argument(
        "--eval", type=Path, help="run folder with eval_<split>/ (iou)"
    )
    ap.add_argument(
        "--splits",
        nargs="+",
        default=["test_interp", "test_extrap"],
        help="splits to plot (iou)",
    )
    ap.add_argument("--runs", nargs="+", type=int, help="runs to lay out")
    ap.add_argument(
        "--renders", type=Path, default=Path("out"), help="render folder"
    )
    ap.add_argument(
        "--logs",
        type=Path,
        default=Path("out/timing"),
        help="folder of time_methods.sh logs (timing)",
    )
    ap.add_argument("--fig", type=Path, default=Path("figures"))
    args = ap.parse_args(argv)
    if args.what == "iou":
        if args.eval is None:
            ap.error("iou needs --eval")
        for split in args.splits:
            print(fig_iou(args.eval, split, args.fig))
    elif args.what == "views":
        if not args.runs:
            ap.error("views needs --runs")
        sp = pd.read_csv(SPLITS_CSV).set_index("run")
        for run in args.runs:
            name = SPLIT_TITLES.get(sp.split[run], sp.split[run]).split()[0]
            title = f"{name} run {run}, slant {sp.slant[run]:.1f}°"
            for domain in (False, True):
                print(fig_views(run, title, args.renders, args.fig, domain))
    else:
        df = timing_table(args.logs)
        stats = df.drop(columns="run").groupby("method").agg(["mean", "std"])
        print(stats.round(1))
        print(df.groupby("method").run.count())


if __name__ == "__main__":
    main()
