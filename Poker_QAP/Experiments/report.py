import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter

from data import CLASSES

MODELS = ("TabNet", "QSVC")
COLORS = ("#137F79", "#714AB4")
METRICS = {"accuracy": "Accuracy", "macro_f1": "Macro-F1", "balanced_accuracy": "Balanced accuracy",
           "error_rate": "Error rate", "population_accuracy": "UCI-weighted accuracy",
           "fit_s": "Fit", "predict_s": "Predict"}


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def grouped_chart(dest, title, subtitle, labels, means, sds, percent=True):
    fig, ax = plt.subplots(figsize=(8.2, 4.4), layout="constrained")
    x = np.arange(len(labels))
    for i, (model, color) in enumerate(zip(MODELS, COLORS)):
        pos = x + (i - 0.5) * 0.34
        bars = ax.bar(pos, means[i], 0.32, color=color, label=model, zorder=2)
        ax.errorbar(pos, means[i], yerr=sds[i], fmt="none", ecolor="#273244",
                    elinewidth=1.1, capsize=3, zorder=3)
        for bar, val, sd in zip(bars, means[i], sds[i]):
            label = f"{val:.1%}" if percent else f"{val:.1f} s"
            ax.annotate(label, (bar.get_x() + bar.get_width() / 2, val + sd),
                        xytext=(0, 5), textcoords="offset points", ha="center", fontsize=9)
    ax.set_xticks(x, labels)
    ax.set_axisbelow(True)
    ax.grid(axis="y", alpha=0.24)
    ax.spines[["top", "right", "left"]].set_visible(False)
    if percent:
        ax.set_ylim(0, 1.06)
        ax.yaxis.set_major_formatter(PercentFormatter(1))
    else:
        ax.set_ylim(0, max(0.01, np.max(np.asarray(means) + sds)) * 1.22)
        ax.set_ylabel("Wall-clock seconds")
    ax.legend(frameon=False, ncol=2, loc="upper right")
    fig.suptitle(title, ha="left", x=0.01, fontsize=16, fontweight="bold")
    ax.set_title(subtitle, loc="left", fontsize=9, color="#445469", pad=12)
    fig.savefig(dest, dpi=160, bbox_inches="tight")
    plt.close(fig)


def make_results(records, dest):
    grouped = [[r for r in records if r["model"] == model] for model in MODELS]
    n = len(grouped[0])
    seeds = [{r["seed"] for r in rows} for rows in grouped]
    if any(len(rows) != 5 for rows in grouped) or len(seeds[0]) != 5 or seeds[0] != seeds[1]:
        raise ValueError("The comparison needs the same five seeds for both models.")
    dest.mkdir(exist_ok=False)
    fields = ["model", "seed", "n_train", "n_test", *METRICS]
    write_csv(dest / "runs.csv", [{k: row[k] for k in fields} for row in records])
    summary = []
    for model, rows in zip(MODELS, grouped):
        for key in METRICS:
            vals = [r[key] for r in rows]
            summary.append(dict(model=model, metric=key, runs=n, mean=np.mean(vals),
                                sample_sd=np.std(vals, ddof=1)))
    write_csv(dest / "summary.csv", summary)
    for keys, title, filename, percent in [
        (["accuracy", "macro_f1", "balanced_accuracy"], "Poker hand classification", "scores.png", True),
        (["fit_s", "predict_s"], "Training and prediction time", "runtime.png", False),
    ]:
        stats = np.array([[[r[k] for r in rows] for k in keys] for rows in grouped])
        protocol = f"{n} paired runs  ·  {records[0]['n_train']:,} train / {records[0]['n_test']:,} test  ·  mean ± sample SD"
        if not percent and any(r.get("shared_seed_count", 1) > 1 for r in records):
            protocol += "\nQSVC times include one fifth of shared kernel work. Concurrent times can overlap."
        grouped_chart(dest / filename, title, protocol, [METRICS[k] for k in keys],
                      stats.mean(axis=2), stats.std(axis=2, ddof=1), percent)

    matrices = np.array([[r["confusion"] for r in rows] for rows in grouped])
    support = matrices.sum(axis=-1)
    rates = matrices / support[..., None]
    recalls = np.diagonal(rates, axis1=-2, axis2=-1)
    means, sds = recalls.mean(axis=1), recalls.std(axis=1, ddof=1)
    class_rows = [dict(model=model, class_id=j, hand=name, test_support=int(support[i, 0, j]),
                       mean_recall=means[i, j], sample_sd=sds[i, j])
                  for i, model in enumerate(MODELS) for j, name in enumerate(CLASSES)]
    write_csv(dest / "class_recall.csv", class_rows)
    fig, ax = plt.subplots(figsize=(8.4, 5.8), layout="constrained")
    y = np.arange(len(CLASSES))
    for i, model in enumerate(MODELS):
        ax.errorbar(means[i], y + (i - 0.5) * 0.28, xerr=sds[i], fmt="o", color=COLORS[i],
                    markersize=5, capsize=3, label=model)
    ax.set_yticks(y, [f"{s}  (n={k:,})" for s, k in zip(CLASSES, support[0, 0])])
    ax.invert_yaxis()
    ax.set_xlim(-0.04, 1.12)
    ax.set_xticks(np.linspace(0, 1, 6))
    ax.xaxis.set_major_formatter(PercentFormatter(1))
    ax.set_xlabel("Recall")
    ax.grid(axis="x", alpha=0.22)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.legend(frameon=False, loc="lower right")
    fig.suptitle("Which hands did each model recognize?", x=0.01, ha="left",
                 fontsize=16, fontweight="bold")
    ax.set_title("Mean recall ± sample SD across five seeds. Counts refer to the fixed test sample.",
                 loc="left", fontsize=9, color="#445469", pad=10)
    fig.savefig(dest / "class_recall.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.8), layout="constrained", sharey=True)
    for ax, model, matrix in zip(axes, MODELS, rates.mean(axis=1)):
        im = ax.imshow(matrix, vmin=0, vmax=1, cmap="Blues")
        ax.set_xticks(range(10))
        ax.set_yticks(range(10), [f"{i}  {name}" for i, name in enumerate(CLASSES)])
        ax.set_xlabel("Predicted class ID")
        ax.set_title(model)
    axes[0].set_ylabel("True hand")
    fig.colorbar(im, ax=axes, shrink=0.78, format=PercentFormatter(1))
    fig.suptitle("Mean confusion matrix by true class", fontsize=15, fontweight="bold")
    fig.savefig(dest / "confusion.png", dpi=160, bbox_inches="tight")
    plt.close(fig)
