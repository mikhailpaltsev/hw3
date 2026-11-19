"""Тесты для эксперимента по перебору уровней шума.

Проверяют:
- Структуру выходного JSON (noise_sweep.json).
- Корректность расчёта RMSE.
- Воспроизводимость результатов при sigma=0.2.
- Проверку гипотез Г1 и Г2.
- Отсутствие NaN в числовых полях (используется null).
- Наличие всех 25 парных результатов.
- Контракт compute_rmse: не исключать пациентов с неудачными прогнозами.
- Валидацию измерений и patient_id.
- Недействительные повторы: при наличии хотя бы одного недействительного
  повтора Г2 не считается подтверждённой.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from src.noise_sweep import compute_rmse, _is_valid_number

RESULTS_PATH = Path("experiment") / "results" / "noise_sweep.json"
HISTORICAL_PATH = Path("results") / "full_results.json"


@pytest.fixture(scope="session")
def results():
    """Загрузка результатов эксперимента."""
    assert RESULTS_PATH.exists(), (
        f"Файл результатов не найден: {RESULTS_PATH}. "
        "Запустите experiment/run_noise_sweep.py."
    )
    with open(RESULTS_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


@pytest.fixture(scope="session")
def historical():
    """Загрузка исторических результатов ДЗ 2."""
    assert HISTORICAL_PATH.exists(), (
        f"Исторические результаты не найдены: {HISTORICAL_PATH}"
    )
    with open(HISTORICAL_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


# ── Тест 1: Структура JSON ─────────────────────────────────────────────

def test_json_structure(results):
    """Результаты содержат все обязательные ключи."""
    required_keys = ["settings", "pairwise_results", "summary_by_sigma", "hypotheses"]
    for key in required_keys:
        assert key in results, f"Отсутствует ключ: {key}"


def test_settings(results):
    """Настройки соответствуют спецификации."""
    s = results["settings"]
    assert s["n_patients"] == 100
    assert s["seeds"] == [11, 22, 33, 44, 55]
    assert s["sigmas"] == [0.0, 0.1, 0.2, 0.5, 1.0]
    assert s["fit_times"] == [1.0, 2.0, 3.5, 24.0, 48.0]
    assert s["predict_time"] == 72.0
    assert s["n_reps"] == 3


# ── Тест 2: 25 парных результатов ──────────────────────────────────────

def test_pairwise_count(results):
    """Ровно 25 парных результатов (5 sigma × 5 seeds)."""
    assert len(results["pairwise_results"]) == 25


def test_pairwise_coverage(results):
    """Каждый (sigma, seed) встречается ровно один раз."""
    pairs = set()
    for r in results["pairwise_results"]:
        pair = (r["sigma"], r["seed"])
        assert pair not in pairs, f"Дубликат: {pair}"
        pairs.add(pair)
    assert len(pairs) == 25


def test_pairwise_fields(results):
    """Каждый парный результат содержит все обязательные поля."""
    required = ["sigma", "seed", "rmse_exp", "rmse_base", "delta",
                "n_patients", "n_success", "invalid", "failure_reasons"]
    for r in results["pairwise_results"]:
        for field in required:
            assert field in r, f"Отсутствует поле {field} в результате sigma={r['sigma']}, seed={r['seed']}"


# ── Тест 3: Отсутствие NaN, использование null ─────────────────────────

def test_no_nan_in_results(results):
    """В числовых полях нет NaN (должно быть null/None)."""
    for r in results["pairwise_results"]:
        for field in ["rmse_exp", "rmse_base", "delta"]:
            val = r[field]
            if val is not None:
                assert not np.isnan(val), (
                    f"NaN в {field} при sigma={r['sigma']}, seed={r['seed']}"
                )


def test_summary_no_nan(results):
    """В сводных статистиках нет NaN."""
    for sigma_str, summary in results["summary_by_sigma"].items():
        for field in ["mean_rmse_exp", "mean_rmse_base", "mean_delta", "std_delta"]:
            val = summary.get(field)
            if val is not None:
                assert not np.isnan(val), f"NaN в summary sigma={sigma_str}, field={field}"


# ── Тест 4: Корректность расчёта delta ─────────────────────────────────

def test_delta_computation(results):
    """Delta = RMSE_base - RMSE_exp для каждого парного результата."""
    for r in results["pairwise_results"]:
        if r["rmse_exp"] is not None and r["rmse_base"] is not None:
            expected = r["rmse_base"] - r["rmse_exp"]
            assert r["delta"] is not None, (
                f"delta=None при sigma={r['sigma']}, seed={r['seed']}"
            )
            assert abs(r["delta"] - expected) < 1e-10, (
                f"delta не совпадает: {r['delta']} vs {expected}"
            )


# ── Тест 5: Сводные статистики ─────────────────────────────────────────

def test_summary_by_sigma_exists(results):
    """Сводные статистики есть для всех 5 уровней sigma."""
    for sigma in [0.0, 0.1, 0.2, 0.5, 1.0]:
        assert str(sigma) in results["summary_by_sigma"], (
            f"Отсутствует summary для sigma={sigma}"
        )


def test_summary_fields(results):
    """Сводные статистики содержат все обязательные поля."""
    required = ["mean_rmse_exp", "mean_rmse_base", "mean_delta",
                "std_delta", "ci_95", "n_success", "invalid_repeats"]
    for sigma_str, summary in results["summary_by_sigma"].items():
        for field in required:
            assert field in summary, f"Отсутствует поле {field} в summary sigma={sigma_str}"


def test_ci_95_structure(results):
    """95%-й доверительный интервал — массив из двух чисел."""
    for sigma_str, summary in results["summary_by_sigma"].items():
        ci = summary.get("ci_95")
        if ci is not None:
            assert len(ci) == 2, f"ci_95 должен содержать 2 элемента, sigma={sigma_str}"
            assert ci[0] <= ci[1], f"ci_95[0] > ci_95[1], sigma={sigma_str}"


# ── Тест 6: Проверка гипотез ───────────────────────────────────────────

def test_hypotheses_structure(results):
    """Гипотезы Г1 и Г2 присутствуют."""
    h = results["hypotheses"]
    assert "G1" in h, "Отсутствует гипотеза G1"
    assert "G2" in h, "Отсутствует гипотеза G2"
    for h_name in ["G1", "G2"]:
        assert "pass" in h[h_name], f"Отсутствует поле 'pass' в {h_name}"
        assert "detail" in h[h_name], f"Отсутствует поле 'detail' в {h_name}"


def test_g2_passes(results):
    """Г2 должна быть подтверждена (нижняя граница CI > 0 и mean_delta >= 0.2)."""
    g2 = results["hypotheses"]["G2"]
    assert g2["pass"] is True, (
        f"Г2 не подтверждена: {g2['detail']}"
    )


def test_g1_passes(results):
    """Г1 должна быть подтверждена (RMSE_exp при sigma=1.0 выше, чем при sigma=0)."""
    g1 = results["hypotheses"]["G1"]
    assert g1["pass"] is True, (
        f"Г1 не подтверждена: {g1['detail']}"
    )


# ── Тест 7: Воспроизводимость при sigma=0.2 ─────────────────────────────

def test_reproducibility_sigma_02(results, historical):
    """Результаты при sigma=0.2 воспроизводят исторические (в пределах 10%)."""
    hist_per_seed = historical.get("per_seed", {})
    hist_mean_delta = historical.get("mean_delta")

    sigma_02_results = [
        r for r in results["pairwise_results"] if r["sigma"] == 0.2
    ]
    assert len(sigma_02_results) == 5, "Ожидалось 5 результатов при sigma=0.2"

    for r in sigma_02_results:
        seed_str = str(r["seed"])
        if seed_str in hist_per_seed:
            hist_rmse_exp = hist_per_seed[seed_str]["rmse_exp"]
            hist_rmse_base = hist_per_seed[seed_str]["rmse_baseline"]
            hist_delta = hist_per_seed[seed_str]["delta"]

            if hist_rmse_exp > 0:
                rel_err = abs(r["rmse_exp"] - hist_rmse_exp) / hist_rmse_exp
                assert rel_err < 0.10, (
                    f"sigma=0.2, seed={r['seed']}: "
                    f"rel_err RMSE_exp = {rel_err:.2%} > 10% "
                    f"(exp={r['rmse_exp']}, hist={hist_rmse_exp})"
                )
            if hist_delta > 0:
                rel_err = abs(r["delta"] - hist_delta) / hist_delta
                assert rel_err < 0.10, (
                    f"sigma=0.2, seed={r['seed']}: "
                    f"rel_err delta = {rel_err:.2%} > 10% "
                    f"(exp={r['delta']}, hist={hist_delta})"
                )

    current_mean_delta = results["summary_by_sigma"]["0.2"]["mean_delta"]
    if hist_mean_delta is not None and hist_mean_delta > 0:
        rel_err = abs(current_mean_delta - hist_mean_delta) / hist_mean_delta
        assert rel_err < 0.10, (
            f"sigma=0.2: rel_err mean_delta = {rel_err:.2%} > 10% "
            f"(exp={current_mean_delta}, hist={hist_mean_delta})"
        )


# ── Тест 8: Монотонность RMSE_exp по sigma ─────────────────────────────

def test_rmse_exp_monotonicity(results):
    """RMSE_exp не убывает с ростом sigma (описательное свойство)."""
    sigmas_sorted = [0.0, 0.1, 0.2, 0.5, 1.0]
    rmse_values = []
    for sigma in sigmas_sorted:
        summary = results["summary_by_sigma"][str(sigma)]
        rmse_values.append(summary["mean_rmse_exp"])

    for i in range(1, len(rmse_values)):
        assert rmse_values[i] >= rmse_values[i - 1] - 0.01, (
            f"RMSE_exp не монотонен: sigma={sigmas_sorted[i-1]}={rmse_values[i-1]:.4f}, "
            f"sigma={sigmas_sorted[i]}={rmse_values[i]:.4f}"
        )


# ── Тест 9: Положительные RMSE ─────────────────────────────────────────

def test_positive_rmse(results):
    """Все RMSE > 0 (кроме случаев с NaN)."""
    for r in results["pairwise_results"]:
        if r["rmse_exp"] is not None:
            assert r["rmse_exp"] >= 0, (
                f"Отрицательный RMSE_exp при sigma={r['sigma']}, seed={r['seed']}"
            )
        if r["rmse_base"] is not None:
            assert r["rmse_base"] >= 0, (
                f"Отрицательный RMSE_base при sigma={r['sigma']}, seed={r['seed']}"
            )


# ── Тест 10: Все пациенты учтены ───────────────────────────────────────

def test_all_patients_counted(results):
    """n_patients = 100 для каждого парного результата."""
    for r in results["pairwise_results"]:
        assert r["n_patients"] == 100, (
            f"n_patients != 100 при sigma={r['sigma']}, seed={r['seed']}"
        )


def test_n_success_bounds(results):
    """n_success в диапазоне [0, 100]."""
    for r in results["pairwise_results"]:
        assert 0 <= r["n_success"] <= 100, (
            f"n_success вне диапазона: {r['n_success']} при "
            f"sigma={r['sigma']}, seed={r['seed']}"
        )


# ── Тест 11: Контракт compute_rmse ─────────────────────────────────────

def test_compute_rmse_valid():
    """Корректные данные возвращают RMSE."""
    preds = [1.0, 2.0, 3.0]
    truths = [1.1, 2.1, 3.1]
    rmse, err = compute_rmse(preds, truths, 3)
    assert rmse is not None
    assert err is None
    assert rmse > 0


def test_compute_rmse_length_mismatch():
    """Несовпадение длин возвращает ошибку."""
    preds = [1.0, 2.0]
    truths = [1.0, 2.0, 3.0]
    rmse, err = compute_rmse(preds, truths, 3)
    assert rmse is None
    assert err is not None
    assert "length_mismatch" in err


def test_compute_rmse_none_in_predictions():
    """None в прогнозах возвращает ошибку."""
    preds = [1.0, None, 3.0]
    truths = [1.0, 2.0, 3.0]
    rmse, err = compute_rmse(preds, truths, 3)
    assert rmse is None
    assert err is not None
    assert "invalid_prediction" in err


def test_compute_rmse_nan_in_predictions():
    """NaN в прогнозах возвращает ошибку."""
    preds = [1.0, float("nan"), 3.0]
    truths = [1.0, 2.0, 3.0]
    rmse, err = compute_rmse(preds, truths, 3)
    assert rmse is None
    assert err is not None
    assert "invalid_prediction" in err


def test_compute_rmse_inf_in_predictions():
    """Inf в прогнозах возвращает ошибку."""
    preds = [1.0, float("inf"), 3.0]
    truths = [1.0, 2.0, 3.0]
    rmse, err = compute_rmse(preds, truths, 3)
    assert rmse is None
    assert err is not None
    assert "invalid_prediction" in err


def test_compute_rmse_none_in_truths():
    """None в истинах возвращает ошибку."""
    preds = [1.0, 2.0, 3.0]
    truths = [1.0, None, 3.0]
    rmse, err = compute_rmse(preds, truths, 3)
    assert rmse is None
    assert err is not None
    assert "invalid_truth" in err


def test_compute_rmse_negative_inf():
    """-Inf в прогнозах возвращает ошибку."""
    preds = [1.0, float("-inf"), 3.0]
    truths = [1.0, 2.0, 3.0]
    rmse, err = compute_rmse(preds, truths, 3)
    assert rmse is None
    assert err is not None
    assert "invalid_prediction" in err


def test_is_valid_number():
    """Проверка функции _is_valid_number."""
    assert bool(_is_valid_number(1.0)) is True
    assert bool(_is_valid_number(0.0)) is True
    assert bool(_is_valid_number(-1.0)) is True
    assert _is_valid_number(None) is False
    assert _is_valid_number(float("nan")) is False
    assert _is_valid_number(float("inf")) is False
    assert _is_valid_number(float("-inf")) is False
    assert _is_valid_number("abc") is False


# ── Тест 12: Недействительные повторы ──────────────────────────────────

def test_no_invalid_repeats(results):
    """В текущем эксперименте нет недействительных повторов."""
    for r in results["pairwise_results"]:
        assert not r["invalid"], (
            f"Недействительный повтор: sigma={r['sigma']}, seed={r['seed']}, "
            f"reasons={r['failure_reasons']}"
        )


def test_summary_invalid_repeats_zero(results):
    """Сводные статистики показывают 0 недействительных повторов."""
    for sigma_str, summary in results["summary_by_sigma"].items():
        assert summary["invalid_repeats"] == 0, (
            f"Недействительные повторы > 0 для sigma={sigma_str}"
        )


# ── Тест 13: Фиксация причин неудач ────────────────────────────────────

def test_failure_reasons_present(results):
    """Поле failure_reasons присутствует во всех парных результатах."""
    for r in results["pairwise_results"]:
        assert "failure_reasons" in r, "Отсутствует поле failure_reasons"
        assert isinstance(r["failure_reasons"], list), "failure_reasons должен быть списком"


def test_total_failures_count(results):
    """total_failures соответствует сумме причин неудач."""
    total = sum(len(r["failure_reasons"]) for r in results["pairwise_results"])
    assert results["total_failures"] == total, (
        f"total_failures={results['total_failures']}, expected={total}"
    )