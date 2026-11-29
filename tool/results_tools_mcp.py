"""MCP-проверка таблицы результатов исследования I-131.
[порождено] Адаптация стартового примера курса; проверка --selftest.
"""
from __future__ import annotations

import json
import math
import tempfile
import sys
from pathlib import Path

try:                       # пакет mcp 1.x
    from mcp.server.fastmcp import FastMCP
except ImportError:
    try:                   # пакет mcp 2.x
        from mcp.server.mcpserver import MCPServer as FastMCP
    except ImportError:    # без пакета mcp работают режимы --selftest и --lint
        class FastMCP:     # type: ignore[no-redef]
            def __init__(self, name: str) -> None:
                self.name = name

            def tool(self):
                return lambda f: f

            def run(self) -> None:
                sys.exit("нет пакета mcp: запускайте интерпретатором из окружения учебного агента")

if sys.platform == "win32":  # протокол MCP — UTF-8
    for _stream in (sys.stdin, sys.stdout, sys.stderr):
        try:
            _stream.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
        except Exception:
            pass

mcp = FastMCP("results-tools")

COLUMNS = ("sigma", "rmse_exp", "rmse_base", "delta", "ci_low", "ci_high")
HEADER = "| " + " | ".join(COLUMNS) + " |"


def cells(line: str) -> list[str]:
    return [v.strip() for v in line.strip().strip("|").split("|")]


@mcp.tool()
def verify_results_table(path: str, results_path: str = "experiment/results/noise_sweep.json") -> str:
    """Проверить численную таблицу результатов исследования I-131 по исходному JSON.
    Вызывать для проверки RMSE, разности ошибок и границ доверительного интервала.
    path — файл Markdown с одной таблицей и без дополнительного текста;
    results_path — файл результатов noise_sweep.json. Можно использовать абсолютные пути.
    Столбцы: sigma, rmse_exp, rmse_base, delta, ci_low, ci_high; все уровни шума по одному разу.
    Числа с десятичной точкой, допускается округление до четырёх знаков после точки.
    Возвращает JSON с ok, checked_rows и errors; ничего не изменяет.
    """
    errors: list[str] = []
    checked = 0
    seen: set[float] = set()
    try:
        data = json.loads(Path(results_path).expanduser().read_text(encoding="utf-8"))
        expected = {}
        for key, value in data["summary_by_sigma"].items():
            sigma = float(key)
            if not math.isfinite(sigma) or sigma in expected:
                raise ValueError("invalid or duplicate sigma in source")
            values = [value["mean_rmse_exp"], value["mean_rmse_base"],
                      value["mean_delta"], *value["ci_95"]]
            if len(values) != 5 or not all(math.isfinite(v) for v in values):
                raise ValueError("invalid reference values")
            expected[sigma] = values
        if not expected or set(map(float, data["settings"]["sigmas"])) != set(expected):
            raise ValueError("source summary does not match settings.sigmas")
        lines = [(i, s.strip()) for i, s in enumerate(
            Path(path).expanduser().read_text(encoding="utf-8").splitlines(), 1) if s.strip()]
        if len(lines) < 2 or cells(lines[0][1]) != list(COLUMNS):
            errors.append("Expected header: " + HEADER)
        elif len(cells(lines[1][1])) != 6 or not all(
            len(s) >= 3 and set(s) == {"-"} for s in cells(lines[1][1])
        ):
            errors.append("Invalid Markdown separator")
        else:
            for number, line in lines[2:]:
                try:
                    fields = cells(line)
                    if len(fields) != 6:
                        raise ValueError("expected six columns")
                    vals = [float(v) for v in fields]
                    if not all(math.isfinite(v) for v in vals):
                        raise ValueError("non-finite number")
                    sigma = vals[0]
                    if sigma not in expected or sigma in seen:
                        raise ValueError("unknown or duplicate sigma")
                    seen.add(sigma)
                    checked += 1
                    for name, actual, ref in zip(COLUMNS[1:], vals[1:], expected[sigma]):
                        if not math.isclose(actual, ref, rel_tol=0, abs_tol=0.000050000001):
                            errors.append(f"line {number}: {name}={actual}, expected {ref:.4f}")
                except ValueError as exc:
                    errors.append(f"line {number}: {exc}")
        missing = sorted(set(expected) - seen)
        if missing:
            errors.append(f"Missing sigma: {missing}")
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        errors.append(f"Cannot verify: {exc}")
    return json.dumps({"ok": not errors, "checked_rows": checked, "errors": errors}, ensure_ascii=False)


def selftest() -> None:
    """Положительная и отрицательные проверки на независимом тестовом примере."""
    fixture = {"settings": {"sigmas": [1.0]}, "summary_by_sigma": {"1.0": {
        "mean_rmse_exp": 0.51041, "mean_rmse_base": 2.66052,
        "mean_delta": 2.15011, "ci_95": [2.07321, 2.22701]}}}
    base = HEADER + "\n| --- | --- | --- | --- | --- | --- |\n"
    row = "| 1.0 | 0.5104 | 2.6605 | 2.1501 | 2.0732 | 2.2270 |\n"
    with tempfile.TemporaryDirectory() as directory:
        source = Path(directory) / "results.json"
        draft = Path(directory) / "draft.md"
        source.write_text(json.dumps(fixture), encoding="utf-8")
        def check(text: str) -> dict:
            draft.write_text(text, encoding="utf-8")
            return json.loads(verify_results_table(str(draft), str(source)))
        assert check(base + row)["ok"]
        for wrong in (base + row.replace("2.1501", "2.1800"), base,
                      base + row + row, base + row.replace("1.0 |", "9.0 |"),
                      base + row.replace("0.5104", "nan"), base + row + "unverified prose\n"):
            assert not check(wrong)["ok"], wrong
        print("verify_results_table: 7/7 selftests passed")


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        selftest()
    elif "--check" in sys.argv:
        args = sys.argv[sys.argv.index("--check") + 1:]
        if len(args) not in (1, 2):
            sys.exit("Usage: --check TABLE.md [RESULTS.json]")
        result = verify_results_table(*args)
        print(result)
        sys.exit(0 if json.loads(result)["ok"] else 1)
    else:
        mcp.run()
