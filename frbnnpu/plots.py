"""Headless reconstructions of Figures 1–7. Labels follow the PU interpretation."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
from scipy.stats import gaussian_kde

BLUE, ORANGE, INK, RED = "#216596", "#E69B56", "#172D43", "#B12642"
LABELS = [r"$\Delta t_r$ (ms)", r"$\log_{10} E$ (erg)", r"$\log_{10} L$ (erg/s)",
          r"$\log_{10} T_B$ (K)", r"$Q$"]
STYLE = {"font.size": 10, "font.family": "DejaVu Sans", "axes.spines.top": False,
         "axes.spines.right": False, "axes.edgecolor": "#B3C0CD", "axes.labelcolor": INK,
         "xtick.color": INK, "ytick.color": INK, "text.color": INK, "legend.frameon": False,
         "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.titlepad": 12,
         "axes.axisbelow": True, "pdf.fonttype": 42}


def grid(ax, axis="y"):
    ax.grid(axis=axis, color="#E3E9EF", lw=0.75)


def save(fig, directory, stem, mode):
    fig.text(.985, .02, mode,
             ha="right", color="#546B7F", fontsize=8)
    fig.tight_layout(rect=(0, .045, 1, .99), pad=1.3)
    for ext in ("pdf", "png"):
        fig.savefig(directory / (stem + "." + ext), dpi=170, facecolor="white")
    plt.close(fig)


def matrix(ax, metrics, name):
    n = np.array(metrics["counts"]).reshape(2, 2)
    colors = LinearSegmentedColormap.from_list("counts", ["#EBF3F8", "#115888"])
    ax.imshow(n, cmap=colors, vmin=0, vmax=n.max(), aspect="auto")
    for (i, j), v in np.ndenumerate(n):
        ax.text(j, i, f"{v:,}", ha="center", va="center", weight="bold", fontsize=17,
                color="white" if v > .55*n.max() else INK)
    ax.set_xticks([0, 1], ["Low score", "High score"])
    ax.set_yticks([0, 1], ["Unlabeled", "Confirmed\nrepeater"])
    ax.set_title(name + f"  ·  n = {n.sum():,}")
    ax.set_xlabel(f"Threshold 0.5     |     Known-repeater recall {metrics['recall']:.2%}", labelpad=12)
    ax.tick_params(length=0, pad=8)
    for s in ax.spines.values():
        s.set_visible(False)


def roc_plot(ax, curve, summary):
    grid(ax, "both")
    ax.plot([0, 1], [0, 1], "--", color="#9AABB9", lw=1.3)
    ax.plot(curve.apparent_fpr, curve.tpr, color=BLUE, lw=2.1)
    ax.text(.94, .12, f"AUC = {summary['auc']:.3f}", ha="right",
            transform=ax.transAxes, fontsize=13, weight="bold", color=BLUE)
    ax.set(xlim=(-.01, 1.01), ylim=(-.01, 1.025), xlabel="Apparent false positive rate",
           ylabel="True positive rate")
    ax.set_title("Training ROC")


def importance_plot(ax, importance):
    order = np.argsort(importance)
    grid(ax, "x")
    ax.barh(np.arange(5), importance[order], color=BLUE, height=.63)
    ax.set_yticks(np.arange(5), [LABELS[i].split(" (")[0] for i in order])
    ax.set_xlabel("Mean absolute attribution")
    ax.set_title("Full sample  ·  Deep SHAP")


def render(directory, full, curve, metrics, importance, mode):
    directory.mkdir(exist_ok=True, parents=True)
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, 2, figsize=(10.8, 3.95))
        roc_plot(axes[0], curve, metrics["train"])
        importance_plot(axes[1], importance)
        save(fig, directory, "overview", mode)

        keys = ["peak_mhz", "band_mhz", "width_ms", "log_energy", "log_luminosity", "log_tb", "q"]
        labels = [r"$\nu_p$ (MHz)", r"$\Delta\nu_r$ (MHz)"] + LABELS
        fig, axes = plt.subplots(2, 4, figsize=(13, 6))
        for ax, key, label in zip(axes.flat, keys, labels):
            grid(ax)
            edges = np.histogram_bin_edges(full[key], bins=10)
            ax.hist(full.loc[full.label == 0, key], bins=edges, color=ORANGE,
                    rwidth=.96, label="Unlabeled")
            ax.hist(full.loc[full.label == 1, key], bins=edges, color=BLUE, rwidth=.96,
                    label="Confirmed repeater")
            ax.set(xlabel=label, ylabel="Sources")
        axes[-1, -1].axis("off")
        axes[-1, -1].legend(*axes[0, 0].get_legend_handles_labels(), loc="center")
        save(fig, directory, "01_distributions", mode)

        fig, ax = plt.subplots(figsize=(5.6, 4.6))
        roc_plot(ax, curve, metrics["train"])
        save(fig, directory, "02_train_roc", mode)
        for num, name, title in [("03", "test", "Test sample"), ("04", "full", "Full sample")]:
            fig, ax = plt.subplots(figsize=(5.9, 4.1))
            matrix(ax, metrics[name], title)
            save(fig, directory, num + "_" + name + "_matrix", mode)

        fig, ax = plt.subplots(figsize=(6, 3.6))
        importance_plot(ax, importance)
        save(fig, directory, "05_importance", mode)

        fig, ax = plt.subplots(figsize=(7.4, 5.0))
        grid(ax, "both")
        groups = [(1, BLUE, "High score"), (0, ORANGE, "Low score")]
        for k, color, label in groups:
            g = full[full.predicted == k]
            ax.scatter(g.width_ms, g.q, s=12, color=color, alpha=.75,
                       edgecolor="none", label=label, rasterized=True)
        known = full[full.label == 1]
        ax.scatter(known.width_ms, known.q, s=35, facecolors="none", linewidths=1,
                   edgecolors=RED, label="Confirmed repeater")
        ax.set(xlabel=LABELS[0], ylabel=LABELS[-1], title="Spectral ratio and rest-frame width")
        ax.legend()
        save(fig, directory, "06_q_width", mode)

        fig, ax = plt.subplots(figsize=(6.5, 4.3))
        grid(ax)
        for k, color, label in groups:
            values = full.loc[full.predicted == k, "q_width_ms"].to_numpy()
            if len(values) < 2 or np.ptp(values) == 0:
                ax.plot([], [], color=color, label=label + " (KDE unavailable)")
                continue
            kde = gaussian_kde(values)
            x = np.linspace(0, values.max() + 3 * np.sqrt(kde.covariance.item()), 200)
            y = kde(x)
            ax.plot(x, y, color=color, label=label)
            ax.fill_between(x, y, alpha=.28, color=color)
        ax.set(xlim=(0, 6), ylim=(0, None), xlabel=r"$Q\,\Delta t_r$ (ms)", ylabel="Density",
               title="Time–frequency product by predicted group")
        ax.legend()
        save(fig, directory, "07_q_width_density", mode)
