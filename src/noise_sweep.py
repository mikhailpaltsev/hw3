"""Генерация синтетических данных с масштабируемым шумом и расчёт RMSE.

Функции для эксперимента по исследованию устойчивости одноэкспоненциальной
модели прогнозирования мощности дозы к искусственному шуму измерений.

Параметры
--------
n_patients : int
    Количество синтетических пациентов.
seed : int
    Начальное состояние генератора случайных чисел.
fit_times : list[float]
    Временные точки подгонки: [1, 2, 3.5, 24, 48] ч.
predict_time : float
    Контрольная точка прогноза: 72 ч.
noise_sigma : float
    Стандартное отклонение шума (мкЗв/ч).
n_reps : int
    Число измерений на каждую временную точку (по умолчанию 3).

Возвращаемые значения
---------------------
patient_params : dict
    {patient_id: {"A": float, "lam": float}} — истинные параметры.
measurements : dict
    {patient_id: {time: [m1, m2, m3]}} — измерения с шумом.
ground_truth_72 : dict
    {patient_id: float} — истинное значение в 72 ч (без шума).
"""

from __future__ import annotations

import numpy as np

from src.exponential import BACKGROUND, dose_rate


def generate_noise_sweep_data(
    n_patients: int = 100,
    seed: int = 11,
    fit_times: list[float] | None = None,
    predict_time: float = 72.0,
    noise_sigma: float = 0.2,
    n_reps: int = 3,
) -> tuple[dict, dict, dict]:
    """Генерация данных для одного (seed, sigma) прогона.

    Параметры A и lambda генерируются один раз на seed.
    Базовый шум генерируется один раз на seed, затем масштабируется на sigma.
    Это обеспечивает одинаковые истинные параметры и одинаковые реализации
    стандартных случайных отклонений между уровнями sigma.

    Returns
    -------
    patient_params : dict
        Истинные параметры каждого пациента.
    measurements : dict
        Измерения с шумом.
    ground_truth_72 : dict
        Истинные значения в контрольной точке 72 ч.
    """
    if fit_times is None:
        fit_times = [1.0, 2.0, 3.5, 24.0, 48.0]

    rng = np.random.RandomState(seed)

    # Генерация параметров (однажды на seed)
    A = rng.uniform(5.0, 30.0, n_patients)
    lam = rng.uniform(0.005, 0.03, n_patients)

    patient_params = {}
    for i in range(n_patients):
        pid = f"SYNTH_{seed}_{i:04d}"
        patient_params[pid] = {"A": float(A[i]), "lam": float(lam[i])}

    # Генерация базового шума N(0, 1) (однажды на seed)
    # Размерность: n_patients x n_fit_times x n_reps
    base_noise = rng.standard_normal((n_patients, len(fit_times), n_reps))

    measurements = {}
    ground_truth_72 = {}

    for i in range(n_patients):
        pid = f"SYNTH_{seed}_{i:04d}"
        measurements[pid] = {}

        # Истинное значение в 72 ч (без шума)
        true_72 = dose_rate(predict_time, A[i], lam[i])
        ground_truth_72[pid] = float(true_72)

        # Измерения с шумом: true_val + sigma * base_noise
        for j, t in enumerate(fit_times):
            true_val = dose_rate(t, A[i], lam[i])
            noise = noise_sigma * base_noise[i, j, :]
            measurements[pid][t] = (true_val + noise).tolist()

    return patient_params, measurements, ground_truth_72


def _is_valid_number(v) -> bool:
    """Проверка, что значение — конечное число (не None, не NaN, не Inf)."""
    if v is None:
        return False
    try:
        return bool(np.isfinite(float(v)))
    except (TypeError, ValueError):
        return False


def compute_rmse(
    predictions: list,
    truths: list,
    expected_n: int,
) -> tuple[float | None, str | None]:
    """RMSE между прогнозами и истинными значениями.

    Контракт:
    - predictions и truths должны иметь одинаковую длину expected_n.
    - Все значения должны быть конечными числами (не None, не NaN, не Inf).
    - Если контракт нарушен — возвращаем (None, причина_недействительности).

    Parameters
    ----------
    predictions : list
        Список прогнозов (может содержать None при неудаче метода).
    truths : list
        Список истинных значений.
    expected_n : int
        Ожидаемое количество пациентов.

    Returns
    -------
    (rmse, error) : tuple
        rmse — значение RMSE или None при недействительном повторе.
        error — строка с причиной недействительности или None.
    """
    # Проверка длины
    if len(predictions) != expected_n:
        return None, f"length_mismatch: predictions={len(predictions)}, expected={expected_n}"
    if len(truths) != expected_n:
        return None, f"length_mismatch: truths={len(truths)}, expected={expected_n}"

    # Проверка на None/NaN/Inf
    for i, (p, t) in enumerate(zip(predictions, truths)):
        if not _is_valid_number(p):
            return None, f"invalid_prediction_at_{i}: p={p}, t={t}"
        if not _is_valid_number(t):
            return None, f"invalid_truth_at_{i}: p={p}, t={t}"

    preds = np.array(predictions, dtype=float)
    trues = np.array(truths, dtype=float)
    rmse = float(np.sqrt(np.mean((preds - trues) ** 2)))

    if not np.isfinite(rmse):
        return None, f"non_finite_rmse: {rmse}"

    return rmse, None