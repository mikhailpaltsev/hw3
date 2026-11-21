#!/usr/bin/env python3
"""Построение рисунка для статьи по шуму.

Читает experiment/results/noise_sweep.json и сохраняет
paper/figure_noise_sweep.pdf.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

RESULTS = Path(__file__).resolve().parents[1] / "experiment" / "results" / "noise_sweep.json"
OUT = Path(__file__).resolve().parent / "figure_noise_sweep.pdf"


def main() -> None:
    with open(RESULTS, "r", encoding="utf-8") as f:
        data = json.load(f)

    sigmas = [0.0, 0.1, 0.2, 0.5, 1.0]
    rmse_exp = []
    rmse_base = []
    mean_delta = []
    ci_lower = []
    ci_upper = []

    for s in sigmas:
        summary = data["summary_by_sigma"][str(s)]
        rmse_exp.append(summary["mean_rmse_exp"])
        rmse_base.append(summary["mean_rmse_base"])
        mean_delta.append(summary["mean_delta"])
        ci = summary["ci_95"]
        ci_lower.append(ci[0])
        ci_upper.append(ci[1])

    fig, ax = plt.subplots(figsize=(7.0, 4.0))

    x = np.arange(len(sigmas))
    w = 0.25

    ax.bar(x - w, rmse_exp, w, label="RMSE экспоненциального",
           color="#2b6cb0", edgecolor="black", linewidth=0.5)
    ax.bar(x, rmse_base, w, label="RMSE базовой линии",
           color="#e07c3d", edgecolor="black", linewidth=0.5)

    yerr_lower = np.array([max(m - l, 0.0) for l, m in zip(ci_lower, mean_delta)])
    yerr_upper = np.array([max(u - m, 0.0) for u, m in zip(mean_delta, ci_upper)])
    ax.errorbar(x + w, mean_delta,
                yerr=[yerr_lower, yerr_upper],
                fmt="o", color="#2d6a4f", capsize=4,
                label="Δ (± 95% CI)",
                markersize=5, capthick=0.8)

    ax.set_xticks(x)
    ax.set_xticklabels([f"{s}" for s in sigmas])
    ax.set_xlabel("$\\sigma$, мкЗв/ч")
    ax.set_ylabel("RMSE, мкЗв/ч")
    ax.set_title("RMSE прогноза мощности дозы на 72-м часу")
    ax.legend(fontsize=7, loc="upper left", framealpha=0.9)
    ax.grid(axis="y", alpha=0.3)

    fig.tight_layout()
    fig.savefig(str(OUT), dpi=300)
    print(f"Сохранено: {OUT}")


if __name__ == "__main__":
    main()