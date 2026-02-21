"""
yolo_sweep_analysis.py
─────────────────────────────────────────────────────────────────────────────
Lee sweep_results.csv generado por yolo_sweep.py y produce figuras de
investigación comparando los modelos a lo largo de cada hiperparámetro.

Figuras generadas
─────────────────
  Fig 1  – Efecto de cada hiperparámetro por métrica  (grid: métricas × params)
  Fig 2  – Heatmaps lr0 × batch para cada modelo      (una columna por modelo)
  Fig 3  – Distribución de métricas por modelo        (violin + strip)
  Fig 4  – Scatter Precision vs Recall (coloreado por métrica global mAP50-95)
  Fig 5  – Tiempo de entrenamiento vs mAP50-95        (burbuja = batch size)
  Fig 6  – Radar de rendimiento promedio por modelo

Uso
───
    python yolo_sweep_analysis.py                          # lee sweep_results.csv
    python yolo_sweep_analysis.py --csv mis_resultados.csv # ruta custom
    python yolo_sweep_analysis.py --demo                   # genera datos ficticios
"""

import argparse
import itertools
import os
import warnings

import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────────────────────
#  ESTILO  (publication-ready)
# ─────────────────────────────────────────────────────────────────────────────
plt.rcParams.update({
    "font.family":        "DejaVu Sans",
    "font.size":          10,
    "axes.titlesize":     11,
    "axes.labelsize":     10,
    "axes.spines.top":    False,
    "axes.spines.right":  False,
    "axes.grid":          True,
    "axes.grid.axis":     "y",
    "grid.color":         "#e0e0e0",
    "grid.linewidth":     0.6,
    "legend.frameon":     False,
    "legend.fontsize":    9,
    "figure.dpi":         150,
    "savefig.dpi":        300,
    "savefig.bbox":       "tight",
    "xtick.direction":    "out",
    "ytick.direction":    "out",
})

# Paleta de modelos (extendible)
MODEL_PALETTE = [
    "#1f77b4",   # azul    → yolov8n
    "#d62728",   # rojo    → yolov8s
    "#2ca02c",   # verde   → yolov8m
    "#9467bd",   # púrpura → yolov8l
    "#8c564b",   # marrón
    "#e377c2",   # rosa
]
MARKERS = ["o", "s", "^", "D", "v", "P"]

METRICS = ["mAP50", "mAP50_95", "precision", "recall"]
METRIC_LABELS = {
    "mAP50":     "mAP@50",
    "mAP50_95":  "mAP@50–95",
    "precision": "Precision",
    "recall":    "Recall",
}
PARAMS = ["epochs", "batch", "lr0", "optimizer"]
PARAM_LABELS = {
    "epochs":    "Epochs",
    "batch":     "Batch size",
    "lr0":       "Learning rate",
    "optimizer": "Optimizer",
}

OUTPUT_DIR = "figures"
os.makedirs(OUTPUT_DIR, exist_ok=True)


# ─────────────────────────────────────────────────────────────────────────────
#  DATOS
# ─────────────────────────────────────────────────────────────────────────────

def load_data(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    df = df[df["status"] == "OK"].copy()
    df["model_short"] = df["model"].str.replace(r"\.pt$", "", regex=True)
    for m in METRICS:
        df[m] = pd.to_numeric(df[m], errors="coerce")
    return df


def generate_demo() -> pd.DataFrame:
    """Datos sintéticos para probar sin entrenar."""
    rng = np.random.default_rng(42)
    models    = ["yolov8n.pt", "yolov8s.pt"]
    epochs    = [30, 50]
    batches   = [8, 16]
    lrs       = [0.01, 0.001]
    optimizers = ["SGD", "Adam"]
    rows = []
    for combo in itertools.product(models, epochs, batches, lrs, optimizers):
        mdl, ep, bs, lr, opt = combo
        base  = 0.60 if "yolov8s" in mdl else 0.52
        base += 0.04 * (ep / 50) + 0.01 * (16 / bs) + 0.02 * (lr < 0.005)
        base += 0.02 * (opt == "Adam")
        noise = rng.normal(0, 0.015)
        rows.append({
            "model":          mdl,
            "epochs":         ep,
            "batch":          bs,
            "lr0":            lr,
            "optimizer":      opt,
            "mAP50":          np.clip(base + noise, 0, 1),
            "mAP50_95":       np.clip(base * 0.65 + noise * 0.5, 0, 1),
            "precision":      np.clip(base + 0.02 + rng.normal(0, 0.015), 0, 1),
            "recall":         np.clip(base - 0.01 + rng.normal(0, 0.015), 0, 1),
            "train_time_min": ep * bs * 0.035 + rng.uniform(1, 6),
            "status":         "OK",
        })
    return pd.DataFrame(rows)


def model_style(models):
    """Devuelve dicts color y marker indexados por nombre de modelo."""
    colors  = {m: MODEL_PALETTE[i % len(MODEL_PALETTE)] for i, m in enumerate(models)}
    markers = {m: MARKERS[i % len(MARKERS)]             for i, m in enumerate(models)}
    return colors, markers


# ─────────────────────────────────────────────────────────────────────────────
#  FIG 1 – Efecto de cada hiperparámetro por métrica
# ─────────────────────────────────────────────────────────────────────────────

def fig_param_vs_metric(df: pd.DataFrame):
    models = sorted(df["model_short"].unique())
    colors, _ = model_style(models)

    nrows, ncols = len(METRICS), len(PARAMS)
    fig, axes = plt.subplots(nrows, ncols, figsize=(14, 10), sharey="row")
    fig.suptitle("Efecto de hiperparámetros sobre métricas por modelo",
                 fontsize=13, fontweight="bold", y=1.01)

    for row_i, metric in enumerate(METRICS):
        for col_j, param in enumerate(PARAMS):
            ax = axes[row_i][col_j]

            param_vals = sorted(df[param].unique(),
                                key=lambda x: (isinstance(x, str), x))
            x_pos = np.arange(len(param_vals))

            for mdl in models:
                sub = df[df["model_short"] == mdl]
                means = [sub[sub[param] == v][metric].mean() for v in param_vals]
                sems  = [sub[sub[param] == v][metric].sem()  for v in param_vals]

                ax.plot(x_pos, means, marker="o", color=colors[mdl],
                        label=mdl, linewidth=1.8, markersize=5, zorder=3)
                ax.fill_between(x_pos,
                                np.array(means) - np.array(sems),
                                np.array(means) + np.array(sems),
                                alpha=0.15, color=colors[mdl])

            ax.set_xticks(x_pos)
            ax.set_xticklabels([str(v) for v in param_vals], fontsize=8)
            ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.3f"))

            if col_j == 0:
                ax.set_ylabel(METRIC_LABELS[metric], fontsize=9)
            if row_i == 0:
                ax.set_title(PARAM_LABELS[param], fontsize=10, fontweight="bold")
            if row_i == len(METRICS) - 1:
                ax.set_xlabel(PARAM_LABELS[param], fontsize=9)

    # Leyenda global
    handles = [Line2D([0], [0], color=colors[m], marker="o",
                      linewidth=1.8, markersize=5, label=m) for m in models]
    fig.legend(handles=handles, loc="upper right",
               bbox_to_anchor=(1.12, 1.0), title="Modelo", title_fontsize=9)

    fig.tight_layout()
    path = os.path.join(OUTPUT_DIR, "fig1_param_vs_metric.png")
    fig.savefig(path)
    print(f"  ✓ {path}")
    plt.close(fig)


# ─────────────────────────────────────────────────────────────────────────────
#  FIG 2 – Heatmaps lr0 × batch (por modelo, por métrica)
# ─────────────────────────────────────────────────────────────────────────────

def fig_heatmaps(df: pd.DataFrame):
    models  = sorted(df["model_short"].unique())
    lrs     = sorted(df["lr0"].unique())
    batches = sorted(df["batch"].unique())

    nrows = len(METRICS)
    ncols = len(models)
    fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 3.5 * nrows))
    if ncols == 1:
        axes = np.array([[ax] for ax in axes])  # garantiza 2D
    fig.suptitle("Heatmap lr0 × Batch size por modelo y métrica",
                 fontsize=13, fontweight="bold", y=1.01)

    for row_i, metric in enumerate(METRICS):
        vmin = df[metric].min()
        vmax = df[metric].max()
        for col_j, mdl in enumerate(models):
            ax = axes[row_i][col_j]
            sub = df[df["model_short"] == mdl]

            mat = np.full((len(lrs), len(batches)), np.nan)
            for li, lr in enumerate(lrs):
                for bi, bs in enumerate(batches):
                    vals = sub[(sub["lr0"] == lr) & (sub["batch"] == bs)][metric]
                    if len(vals):
                        mat[li, bi] = vals.mean()

            im = ax.imshow(mat, aspect="auto", cmap="viridis",
                           vmin=vmin, vmax=vmax, origin="upper")
            ax.set_xticks(range(len(batches)))
            ax.set_xticklabels([str(b) for b in batches])
            ax.set_yticks(range(len(lrs)))
            ax.set_yticklabels([str(lr) for lr in lrs])
            ax.set_xlabel("Batch size", fontsize=9)

            # Valores en celdas
            for li in range(len(lrs)):
                for bi in range(len(batches)):
                    if not np.isnan(mat[li, bi]):
                        ax.text(bi, li, f"{mat[li, bi]:.3f}",
                                ha="center", va="center",
                                fontsize=8, color="white",
                                fontweight="bold")

            if col_j == 0:
                ax.set_ylabel(f"{METRIC_LABELS[metric]}\n\nlr0", fontsize=9)
            if row_i == 0:
                ax.set_title(mdl, fontsize=10, fontweight="bold")

            plt.colorbar(im, ax=ax, shrink=0.8, pad=0.02)

    fig.tight_layout()
    path = os.path.join(OUTPUT_DIR, "fig2_heatmaps_lr_batch.png")
    fig.savefig(path)
    print(f"  ✓ {path}")
    plt.close(fig)


# ─────────────────────────────────────────────────────────────────────────────
#  FIG 3 – Violin plots: distribución por modelo y métrica
# ─────────────────────────────────────────────────────────────────────────────

def fig_violin(df: pd.DataFrame):
    models = sorted(df["model_short"].unique())
    colors, _ = model_style(models)

    fig, axes = plt.subplots(1, len(METRICS), figsize=(13, 4.5), sharey=False)
    fig.suptitle("Distribución de métricas por modelo",
                 fontsize=13, fontweight="bold")

    rng = np.random.default_rng(0)

    for ax, metric in zip(axes, METRICS):
        data = [df[df["model_short"] == m][metric].dropna().values for m in models]
        positions = np.arange(1, len(models) + 1)

        parts = ax.violinplot(data, positions=positions,
                              showmedians=True, showextrema=True, widths=0.5)
        for i, pc in enumerate(parts["bodies"]):
            pc.set_facecolor(colors[models[i]])
            pc.set_alpha(0.45)
        for part in ["cmedians", "cmins", "cmaxes", "cbars"]:
            parts[part].set_color("#333333")
            parts[part].set_linewidth(1.2)

        # Strip plot superpuesto
        for i, (mdl, vals) in enumerate(zip(models, data)):
            jitter = rng.uniform(-0.1, 0.1, size=len(vals))
            ax.scatter(positions[i] + jitter, vals,
                       color=colors[mdl], alpha=0.55, s=18, zorder=4)

        ax.set_xticks(positions)
        ax.set_xticklabels(models, fontsize=8, rotation=15, ha="right")
        ax.set_title(METRIC_LABELS[metric], fontsize=10, fontweight="bold")
        ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.3f"))

    fig.tight_layout()
    path = os.path.join(OUTPUT_DIR, "fig3_violin_distribution.png")
    fig.savefig(path)
    print(f"  ✓ {path}")
    plt.close(fig)


# ─────────────────────────────────────────────────────────────────────────────
#  FIG 4 – Scatter Precision vs Recall, coloreado por mAP50-95
# ─────────────────────────────────────────────────────────────────────────────

def fig_precision_recall(df: pd.DataFrame):
    models = sorted(df["model_short"].unique())
    _, markers_map = model_style(models)

    fig, ax = plt.subplots(figsize=(7, 5.5))
    fig.suptitle("Precision – Recall (color = mAP@50–95)",
                 fontsize=12, fontweight="bold")

    norm = mpl.colors.Normalize(vmin=df["mAP50_95"].min(),
                                 vmax=df["mAP50_95"].max())
    cmap = mpl.colormaps["plasma"]

    for mdl in models:
        sub = df[df["model_short"] == mdl]
        sc = ax.scatter(sub["recall"], sub["precision"],
                        c=sub["mAP50_95"], cmap=cmap, norm=norm,
                        marker=markers_map[mdl], s=70, alpha=0.85,
                        edgecolors="#333333", linewidths=0.4, label=mdl, zorder=3)

    cb = fig.colorbar(mpl.cm.ScalarMappable(norm=norm, cmap=cmap),
                      ax=ax, shrink=0.85, pad=0.02)
    cb.set_label("mAP@50–95", fontsize=9)

    ax.set_xlabel("Recall",    fontsize=10)
    ax.set_ylabel("Precision", fontsize=10)
    ax.set_xlim(0, 1.05); ax.set_ylim(0, 1.05)
    ax.set_aspect("equal")
    ax.grid(True, color="#e0e0e0", linewidth=0.6)

    legend_handles = [
        Line2D([0], [0], marker=markers_map[m], color="w",
               markerfacecolor="#555", markersize=8,
               markeredgecolor="#333", label=m)
        for m in models
    ]
    ax.legend(handles=legend_handles, title="Modelo", title_fontsize=9,
              loc="lower left")

    fig.tight_layout()
    path = os.path.join(OUTPUT_DIR, "fig4_precision_recall_scatter.png")
    fig.savefig(path)
    print(f"  ✓ {path}")
    plt.close(fig)


# ─────────────────────────────────────────────────────────────────────────────
#  FIG 5 – Tiempo vs mAP50-95 (burbuja = batch size)
# ─────────────────────────────────────────────────────────────────────────────

def fig_time_vs_map(df: pd.DataFrame):
    if "train_time_min" not in df.columns:
        print("  ! fig5 omitida: sin columna 'train_time_min'")
        return

    models = sorted(df["model_short"].unique())
    colors, markers_map = model_style(models)

    batches   = sorted(df["batch"].unique())
    size_map  = {b: 40 + 120 * (i / max(len(batches) - 1, 1))
                 for i, b in enumerate(batches)}

    fig, ax = plt.subplots(figsize=(7.5, 5))
    fig.suptitle("Tiempo de entrenamiento vs mAP@50–95\n"
                 "(tamaño de burbuja = batch size)",
                 fontsize=12, fontweight="bold")

    for mdl in models:
        sub = df[df["model_short"] == mdl]
        sizes = sub["batch"].map(size_map)
        ax.scatter(sub["train_time_min"], sub["mAP50_95"],
                   s=sizes, color=colors[mdl], marker=markers_map[mdl],
                   alpha=0.75, edgecolors="#333", linewidths=0.4, label=mdl, zorder=3)

    ax.set_xlabel("Tiempo de entrenamiento (min)", fontsize=10)
    ax.set_ylabel("mAP@50–95",                    fontsize=10)
    ax.legend(title="Modelo", title_fontsize=9)

    # Leyenda de tamaño de burbuja
    size_handles = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#999",
               markersize=np.sqrt(size_map[b]), markeredgecolor="#555",
               label=f"batch {b}")
        for b in batches
    ]
    leg2 = ax.legend(handles=size_handles, title="Batch size",
                     title_fontsize=8, loc="lower right", fontsize=8)
    ax.add_artist(leg2)
    handles_model = [
        Line2D([0], [0], marker=markers_map[m], color="w",
               markerfacecolor=colors[m], markersize=8,
               markeredgecolor="#333", label=m)
        for m in models
    ]
    ax.legend(handles=handles_model, title="Modelo", title_fontsize=9, loc="upper left")
    ax.add_artist(leg2)

    fig.tight_layout()
    path = os.path.join(OUTPUT_DIR, "fig5_time_vs_map.png")
    fig.savefig(path)
    print(f"  ✓ {path}")
    plt.close(fig)


# ─────────────────────────────────────────────────────────────────────────────
#  FIG 6 – Radar de rendimiento promedio por modelo
# ─────────────────────────────────────────────────────────────────────────────

def fig_radar(df: pd.DataFrame):
    models = sorted(df["model_short"].unique())
    colors, _ = model_style(models)

    categories = list(METRIC_LABELS.values())
    N = len(categories)
    angles = np.linspace(0, 2 * np.pi, N, endpoint=False).tolist()
    angles += angles[:1]  # cerrar polígono

    fig, ax = plt.subplots(figsize=(6, 6),
                           subplot_kw={"projection": "polar"})
    fig.suptitle("Rendimiento promedio por modelo",
                 fontsize=13, fontweight="bold", y=1.02)

    for mdl in models:
        sub    = df[df["model_short"] == mdl]
        values = [sub[m].mean() for m in METRICS]
        values += values[:1]
        ax.plot(angles, values, color=colors[mdl], linewidth=2, label=mdl)
        ax.fill(angles, values, color=colors[mdl], alpha=0.15)

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(categories, fontsize=10)
    ax.set_ylim(0, 1)
    ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.1f"))
    ax.set_rlabel_position(30)
    ax.grid(color="#cccccc", linewidth=0.7)
    ax.legend(loc="upper right", bbox_to_anchor=(1.3, 1.1),
              title="Modelo", title_fontsize=9)

    fig.tight_layout()
    path = os.path.join(OUTPUT_DIR, "fig6_radar.png")
    fig.savefig(path)
    print(f"  ✓ {path}")
    plt.close(fig)


# ─────────────────────────────────────────────────────────────────────────────
#  FIG 7 – Bar chart: Top-N configuraciones por métrica
# ─────────────────────────────────────────────────────────────────────────────

def fig_top_configs(df: pd.DataFrame, top_n: int = 10):
    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    fig.suptitle(f"Top {top_n} configuraciones por métrica",
                 fontsize=13, fontweight="bold")

    models = sorted(df["model_short"].unique())
    colors, _ = model_style(models)
    color_map = {m: colors[m] for m in models}

    for ax, metric in zip(axes.flatten(), METRICS):
        top = df.nlargest(top_n, metric)[["model_short", "epochs", "batch",
                                           "lr0", "optimizer", metric]].reset_index(drop=True)
        top["config"] = (top["model_short"] + "\nep=" + top["epochs"].astype(str)
                         + " bs=" + top["batch"].astype(str)
                         + "\nlr=" + top["lr0"].astype(str)
                         + " " + top["optimizer"])
        bar_colors = top["model_short"].map(color_map)

        bars = ax.barh(range(len(top)), top[metric], color=bar_colors,
                       edgecolor="#333333", linewidth=0.5, height=0.65)

        ax.set_yticks(range(len(top)))
        ax.set_yticklabels(top["config"], fontsize=7)
        ax.invert_yaxis()
        ax.set_xlabel(METRIC_LABELS[metric], fontsize=9)
        ax.set_title(METRIC_LABELS[metric], fontsize=10, fontweight="bold")
        ax.xaxis.set_major_formatter(mticker.FormatStrFormatter("%.3f"))

        # Etiquetas en barras
        for bar, val in zip(bars, top[metric]):
            ax.text(bar.get_width() + 0.001, bar.get_y() + bar.get_height() / 2,
                    f"{val:.4f}", va="center", fontsize=7)

    # Leyenda de modelo
    legend_handles = [
        FancyBboxPatch((0, 0), 1, 1, boxstyle="round,pad=0.1",
                       facecolor=colors[m], edgecolor="#333", linewidth=0.5,
                       label=m)
        for m in models
    ]
    fig.legend(handles=legend_handles, title="Modelo",
               loc="upper right", bbox_to_anchor=(1.07, 0.98),
               title_fontsize=9, fontsize=8)

    fig.tight_layout()
    path = os.path.join(OUTPUT_DIR, "fig7_top_configs.png")
    fig.savefig(path)
    print(f"  ✓ {path}")
    plt.close(fig)


# ─────────────────────────────────────────────────────────────────────────────
#  TABLA RESUMEN EN CONSOLA
# ─────────────────────────────────────────────────────────────────────────────

def print_summary(df: pd.DataFrame):
    models = sorted(df["model_short"].unique())
    print("\n" + "═" * 70)
    print("  RESUMEN ESTADÍSTICO POR MODELO")
    print("═" * 70)
    for mdl in models:
        sub = df[df["model_short"] == mdl]
        print(f"\n  {mdl}  (n={len(sub)} experimentos)")
        print(f"  {'Métrica':<14} {'Media':>8}  {'Std':>8}  {'Min':>8}  {'Max':>8}")
        print("  " + "-" * 54)
        for metric in METRICS:
            vals = sub[metric].dropna()
            print(f"  {METRIC_LABELS[metric]:<14} "
                  f"{vals.mean():>8.4f}  {vals.std():>8.4f}  "
                  f"{vals.min():>8.4f}  {vals.max():>8.4f}")
    print("\n" + "═" * 70)

    # Mejor config global
    best_idx = df["mAP50_95"].idxmax()
    best = df.loc[best_idx]
    print("\n  ★  MEJOR CONFIGURACIÓN (mAP@50–95)")
    for col in ["model_short", "epochs", "batch", "lr0", "optimizer"] + METRICS:
        if col in best:
            print(f"     {col:<16} {best[col]}")
    print("═" * 70 + "\n")


# ─────────────────────────────────────────────────────────────────────────────
#  MAIN
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Análisis comparativo YOLO sweep")
    parser.add_argument("--csv",  default="sweep_results.csv",
                        help="Ruta al CSV generado por yolo_sweep.py")
    parser.add_argument("--demo", action="store_true",
                        help="Usar datos sintéticos para probar sin CSV")
    parser.add_argument("--topn", type=int, default=10,
                        help="Nro de configuraciones top a mostrar (fig 7)")
    args = parser.parse_args()

    print("\n" + "─" * 50)
    if args.demo:
        print("  Modo DEMO: generando datos sintéticos …")
        df = generate_demo()
        df["model_short"] = df["model"].str.replace(r"\.pt$", "", regex=True)
    else:
        if not os.path.exists(args.csv):
            print(f"  ERROR: no se encontró '{args.csv}'")
            print("  Ejecutá con --demo para probar con datos sintéticos.")
            return
        print(f"  Leyendo {args.csv} …")
        df = load_data(args.csv)

    print(f"  {len(df)} experimentos válidos  |  "
          f"modelos: {sorted(df['model_short'].unique())}")
    print(f"  Figuras → {OUTPUT_DIR}/")
    print("─" * 50)

    print_summary(df)

    print("  Generando figuras …")
    fig_param_vs_metric(df)
    fig_heatmaps(df)
    fig_violin(df)
    fig_precision_recall(df)
    fig_time_vs_map(df)
    fig_radar(df)
    fig_top_configs(df, top_n=args.topn)

    print(f"\n  Listo. {len(os.listdir(OUTPUT_DIR))} archivos en '{OUTPUT_DIR}/'")


if __name__ == "__main__":
    main()