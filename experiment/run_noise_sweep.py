#!/usr/bin/env python3
"""Эксперимент: устойчивость одноэкспоненциальной модели к шуму.

Исследует зависимость RMSE прогноза мощности дозы на 72-м часу от
стандартного отклонения искусственного шума sigma.

Сравнение:
  - Экспоненциальная модель: подгонка D(t) = B + A*exp(-lambda*t) по
    измерениям в 1; 2; 3.5; 24; 48 ч, прогноз на 72 ч.
  - Базовая линия: среднее трёх измерений на 48-м часу как постоянный
    прогноз на 72-й час.

Для каждого уровня sigma и seed рассчитываются:
  - RMSE_exp, RMSE_base, delta = RMSE_base - RMSE_exp.

Сводные статистики по уровням sigma:
  - Среднее RMSE_exp, RMSE_base, delta.
  - Выборочное стандартное отклонение delta.
  - Двусторонний 95%-й доверительный интервал Стьюдента для delta.

Проверка гипотез:
  Г1: RMSE_exp при sigma=1.0 выше, чем при sigma=0.
  Г2: При sigma=1.0 экспоненциальный прогноз сохраняет преимущество
      над базовой линией (нижняя граница 95% CI delta > 0 и
      среднее delta >= 0.2).

Результаты сохраняются в experiment/results/noise_sweep.json.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy import stats

from src.exponential import dose_rate, fit_exponential
from src.noise_sweep import compute_rmse, generate_noise_sweep_data

# ── Константы ──────────────────────────────────────────────────────────

SIGMAS = [0.0, 0.1, 0.2, 0.5, 1.0]
SEEDS = [11, 22, 33, 44, 55]
N_PATIENTS = 100
FIT_TIMES = [1.0, 2.0, 3.5, 24.0, 48.0]
PREDICT_TIME = 72.0
N_REPS = 3
RESULTS_DIR = Path("experiment") / "results"


# ── Вспомогательные функции ────────────────────────────────────────────

def _mean_measurements(measurements: dict) -> dict:
    """Вычислить средние измерения для каждой (patient_id, time_h)."""
    means = {}
    for pid, time_data in measurements.items():
        means[pid] = {}
        for t, reps in time_data.items():
            means[pid][t] = float(np.mean(reps))
    return means


def _validate_measurements(measurements: dict, expected_times: list, expected_n_reps: int) -> list:
    """Проверка полноты измерений для всех пациентов.

    Returns
    -------
    list[str] — список причин неудач (пусто если всё ОК).
    """
    errors = []
    for pid, time_data in sorted(measurements.items()):
        # Проверка наличия всех временных точек
        for t in expected_times:
            if t not in time_data:
                errors.append(f"{pid}: missing time {t}")
                continue
            reps = time_data[t]
            # Проверка количества повторений
            if len(reps) != expected_n_reps:
                errors.append(f"{pid}: time {t} has {len(reps)} reps, expected {expected_n_reps}")
    return errors


def _fit_patient(means: dict) -> dict:
    """Подгонка модели для одного пациента.

    Returns
    -------
    dict с полями: A, lam, half_life, success, error (при неудаче).
    """
    times = sorted(means.keys())
    values = [means[t] for t in times]
    try:
        result = fit_exponential(times, values)
        return {
            "A": result.A,
            "lam": result.lam,
            "half_life": result.half_life,
            "success": True,
        }
    except Exception as exc:
        return {"A": None, "lam": None, "half_life": None, "success": False, "error": str(exc)}


def _baseline_prediction(means: dict) -> float | None:
    """Базовая линия: среднее измерения на 48 ч."""
    if 48.0 in means:
        return means[48.0]
    return None


def _exp_prediction(means: dict, A: float, lam: float) -> float | None:
    """Прогноз экспоненциальной модели на 72 ч."""
    try:
        return dose_rate(PREDICT_TIME, A, lam)
    except Exception:
        return None


def _run_one_run(sigma: float, seed: int) -> dict:
    """Один прогон: один уровень sigma и один seed.

    Возвращает результат с полями:
        sigma, seed, rmse_exp, rmse_base, delta,
        n_patients, n_success,
        invalid (bool) — True если повтор недействителен,
        failure_reasons (list) — причины неудач.
    """
    patient_params, measurements, ground_truth_72 = generate_noise_sweep_data(
        n_patients=N_PATIENTS,
        seed=seed,
        fit_times=FIT_TIMES,
        predict_time=PREDICT_TIME,
        noise_sigma=sigma,
        n_reps=N_REPS,
    )

    # Проверка полноты измерений
    meas_errors = _validate_measurements(measurements, FIT_TIMES, N_REPS)
    if meas_errors:
        return {
            "sigma": sigma,
            "seed": seed,
            "rmse_exp": None,
            "rmse_base": None,
            "delta": None,
            "n_patients": N_PATIENTS,
            "n_success": 0,
            "invalid": True,
            "failure_reasons": [{"type": "measurement_completeness", "reasons": meas_errors}],
        }

    # Проверка согласованности patient_id
    expected_pids = sorted(patient_params.keys())
    actual_pids = sorted(measurements.keys())
    gt_pids = sorted(ground_truth_72.keys())
    if expected_pids != actual_pids or expected_pids != gt_pids:
        return {
            "sigma": sigma,
            "seed": seed,
            "rmse_exp": None,
            "rmse_base": None,
            "delta": None,
            "n_patients": N_PATIENTS,
            "n_success": 0,
            "invalid": True,
            "failure_reasons": [{"type": "patient_id_mismatch", "reasons": [
                f"expected={len(expected_pids)}, measurements={len(actual_pids)}, ground_truth={len(gt_pids)}"
            ]}],
        }

    means = _mean_measurements(measurements)

    exp_preds = []
    base_preds = []
    truths = []
    failure_reasons = []

    for pid in expected_pids:
        truth = ground_truth_72[pid]
        truths.append(truth)

        # Экспоненциальная модель
        fit_result = _fit_patient(means[pid])
        if fit_result["success"]:
            exp_pred = _exp_prediction(means[pid], fit_result["A"], fit_result["lam"])
            if exp_pred is not None:
                exp_preds.append(exp_pred)
            else:
                exp_preds.append(None)
                failure_reasons.append({"pid": pid, "method": "exp", "reason": "exp_prediction failed"})
        else:
            exp_preds.append(None)
            failure_reasons.append({"pid": pid, "method": "exp", "reason": fit_result.get("error", "fit failed")})

        # Базовая линия
        base_pred = _baseline_prediction(means[pid])
        if base_pred is not None:
            base_preds.append(base_pred)
        else:
            base_preds.append(None)
            failure_reasons.append({"pid": pid, "method": "base", "reason": "missing 48h measurement"})

    # Проверка полноты прогнозов
    n_exp_valid = sum(1 for p in exp_preds if p is not None)
    n_base_valid = sum(1 for p in base_preds if p is not None)

    # RMSE рассчитывается строго по всем 100 пациентам
    rmse_exp, exp_error = compute_rmse(exp_preds, truths, N_PATIENTS)
    rmse_base, base_error = compute_rmse(base_preds, truths, N_PATIENTS)

    invalid = False
    if exp_error:
        invalid = True
        failure_reasons.append({"type": "rmse_exp", "reason": exp_error})
    if base_error:
        invalid = True
        failure_reasons.append({"type": "rmse_base", "reason": base_error})

    delta = None
    if not invalid and rmse_exp is not None and rmse_base is not None:
        delta = rmse_base - rmse_exp

    return {
        "sigma": sigma,
        "seed": seed,
        "rmse_exp": rmse_exp,
        "rmse_base": rmse_base,
        "delta": delta,
        "n_patients": N_PATIENTS,
        "n_success": n_exp_valid,
        "n_base_valid": n_base_valid,
        "invalid": invalid,
        "failure_reasons": failure_reasons,
    }


def _compute_summary(results: list[dict]) -> dict:
    """Сводные статистики по списку результатов (одного sigma, разных seeds).

    Если хотя бы один повтор недействителен — все поля сводной статистики = None.
    """
    # Проверяем, что все повторы действительны
    all_valid = all(not r["invalid"] for r in results)
    if not all_valid:
        return {
            "mean_rmse_exp": None,
            "mean_rmse_base": None,
            "mean_delta": None,
            "std_delta": None,
            "ci_95": None,
            "n_success": 0,
            "invalid_repeats": sum(1 for r in results if r["invalid"]),
        }

    deltas = [r["delta"] for r in results]
    deltas = np.array(deltas)

    n = len(deltas)
    mean_rmse_exp = float(np.mean([r["rmse_exp"] for r in results]))
    mean_rmse_base = float(np.mean([r["rmse_base"] for r in results]))
    mean_delta = float(np.mean(deltas))
    std_delta = float(np.std(deltas, ddof=1))
    df_t = n - 1
    ci_lower, ci_upper = stats.t.interval(0.95, df=df_t, loc=mean_delta, scale=std_delta / np.sqrt(n))

    n_success = sum(r["n_success"] for r in results)

    return {
        "mean_rmse_exp": mean_rmse_exp,
        "mean_rmse_base": mean_rmse_base,
        "mean_delta": mean_delta,
        "std_delta": std_delta,
        "ci_95": [ci_lower, ci_upper],
        "n_success": n_success,
        "invalid_repeats": 0,
    }


def _check_hypotheses(summary: dict) -> dict:
    """Проверка гипотез Г1 и Г2.

    Г1: RMSE_exp при sigma=1.0 выше, чем при sigma=0.
    Г2: При sigma=1.0 экспоненциальный прогноз сохраняет преимущество
        над базовой линией (нижняя граница 95% CI delta > 0 и
        среднее delta >= 0.2).

    Если сводная статистика None (недействительные повторы) — гипотеза не подтверждена.
    """
    sigma_0 = summary.get("sigma_0")
    sigma_1 = summary.get("sigma_1")

    # Г1
    g1_rmse_0 = sigma_0["mean_rmse_exp"] if sigma_0 else None
    g1_rmse_1 = sigma_1["mean_rmse_exp"] if sigma_1 else None
    g1_pass = None
    g1_detail = ""
    if g1_rmse_0 is not None and g1_rmse_1 is not None:
        g1_pass = g1_rmse_1 > g1_rmse_0
        g1_detail = f"RMSE_exp(sigma=0)={g1_rmse_0:.4f}, RMSE_exp(sigma=1)={g1_rmse_1:.4f}, diff={g1_rmse_1 - g1_rmse_0:.4f}"
    else:
        g1_detail = "Недостаточно данных для проверки (сводная статистика None)"

    # Г2 (только для sigma=1.0)
    g2_pass = None
    g2_detail = ""
    if sigma_1:
        if sigma_1.get("invalid_repeats", 0) > 0:
            g2_pass = False
            g2_detail = f"Недействительные повторы: {sigma_1['invalid_repeats']}"
        else:
            ci = sigma_1.get("ci_95")
            mean_d = sigma_1.get("mean_delta")
            if ci is not None and mean_d is not None:
                ci_lower, ci_upper = ci
                g2_pass = ci_lower > 0 and mean_d >= 0.2
                g2_detail = (
                    f"mean_delta={mean_d:.4f}, 95% CI=[{ci_lower:.4f}, {ci_upper:.4f}], "
                    f"ci_lower>0: {ci_lower > 0}, mean>=0.2: {mean_d >= 0.2}"
                )
            else:
                g2_detail = "Недостаточно данных для проверки (сводная статистика None)"

    return {
        "G1": {
            "description": "RMSE_exp при sigma=1.0 выше, чем при sigma=0",
            "pass": g1_pass,
            "detail": g1_detail,
        },
        "G2": {
            "description": (
                "При sigma=1.0 экспоненциальный прогноз сохраняет преимущество "
                "над базовой линией (нижняя граница 95% CI delta > 0 и "
                "среднее delta >= 0.2)"
            ),
            "pass": g2_pass,
            "detail": g2_detail,
        },
    }


# ── Основной эксперимент ───────────────────────────────────────────────

def run_noise_sweep() -> dict:
    """Запуск полного эксперимента по перебору уровней шума."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    all_results = {}  # sigma -> [results per seed]
    all_failures = {}  # sigma -> [failures per seed]

    print("=== ШАГ 1: Прогон по всем уровням шума и seed ===")
    for sigma in SIGMAS:
        print(f"\n  sigma = {sigma}...")
        all_results[sigma] = []
        all_failures[sigma] = []
        for seed in SEEDS:
            result = _run_one_run(sigma, seed)
            all_results[sigma].append(result)
            all_failures[sigma].extend(result["failure_reasons"])
            inv = " INVALID" if result["invalid"] else ""
            print(
                f"    seed={seed}: RMSE_exp={result['rmse_exp']}, "
                f"RMSE_base={result['rmse_base']}, delta={result['delta']}, "
                f"success={result['n_success']}/{N_PATIENTS}{inv}"
            )

    print("\n=== ШАГ 2: Сводные статистики ===")
    summaries = {}
    for sigma in SIGMAS:
        summary = _compute_summary(all_results[sigma])
        summaries[sigma] = summary
        inv = summary.get("invalid_repeats", 0)
        inv_str = f" (недействительных: {inv})" if inv > 0 else ""
        print(
            f"  sigma={sigma}: mean_RMSE_exp={summary['mean_rmse_exp']}, "
            f"mean_RMSE_base={summary['mean_rmse_base']}, "
            f"mean_delta={summary['mean_delta']}, "
            f"std_delta={summary['std_delta']}, "
            f"95% CI={summary['ci_95']}{inv_str}"
        )

    print("\n=== ШАГ 3: Проверка гипотез ===")
    hypothesis_summary = _check_hypotheses({
        "sigma_0": summaries.get(0.0),
        "sigma_1": summaries.get(1.0),
    })
    for h_name, h_data in hypothesis_summary.items():
        status = "ПРОЙДЕНА" if h_data["pass"] else "НЕ ПРОЙДЕНА" if h_data["pass"] is not None else "НЕ ПРОВЕРЕНО"
        print(f"  {h_name}: {status}")
        print(f"    {h_data['detail']}")

    # Построение итогового JSON
    pairwise_results = []
    for sigma in SIGMAS:
        for result in all_results[sigma]:
            pairwise_results.append({
                "sigma": result["sigma"],
                "seed": result["seed"],
                "rmse_exp": result["rmse_exp"],
                "rmse_base": result["rmse_base"],
                "delta": result["delta"],
                "n_patients": result["n_patients"],
                "n_success": result["n_success"],
                "n_base_valid": result.get("n_base_valid", result["n_success"]),
                "invalid": result["invalid"],
                "failure_reasons": result["failure_reasons"],
            })

    summary_by_sigma = {}
    for sigma in SIGMAS:
        summary_by_sigma[str(sigma)] = summaries[sigma]

    output = {
        "settings": {
            "n_patients": N_PATIENTS,
            "seeds": SEEDS,
            "sigmas": SIGMAS,
            "fit_times": FIT_TIMES,
            "predict_time": PREDICT_TIME,
            "n_reps": N_REPS,
        },
        "pairwise_results": pairwise_results,
        "summary_by_sigma": summary_by_sigma,
        "hypotheses": hypothesis_summary,
        "total_failures": sum(len(f) for f in all_failures.values()),
    }

    out_path = RESULTS_DIR / "noise_sweep.json"
    # allow_nan=False: NaN и Inf будут заменены на null
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False, allow_nan=False)
    print(f"\n  Результаты сохранены: {out_path}")

    return output


# ── Точка входа ────────────────────────────────────────────────────────

if __name__ == "__main__":
    sys.exit(0 if run_noise_sweep() else 1)