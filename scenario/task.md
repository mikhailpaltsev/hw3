# Задача сценария

Подготовить Markdown-таблицу результатов исследования I-131
по файлу experiment/results/noise_sweep.json.

Источник чисел: summary_by_sigma.

Столбцы:
| sigma | rmse_exp | rmse_base | delta | ci_low | ci_high |

Соответствие полям JSON:
rmse_exp = mean_rmse_exp
rmse_base = mean_rmse_base
delta = mean_delta
ci_low = ci_95[0]
ci_high = ci_95[1]

Все пять уровней шума должны присутствовать ровно один раз.
Результаты округлить до четырёх знаков после точки.
Десятичный разделитель — точка.
Файл должен содержать только Markdown-таблицу.
