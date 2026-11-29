"""text_tools_mcp — пример своего инструмента MCP для учебного агента.

Один инструмент: `text_lint` находит в тексте обороты, которых в академическом тексте быть
не должно (подстрочный перевод, штампы, подводки), и возвращает строки с замечаниями.
Инструмент нужен при написании статьи: модель сама таких оборотов не замечает.

Файл — образец для ДЗ 3. Замените `text_lint` инструментом под потребность своего проекта;
правила оформления остаются: типы аргументов, строка документации, проверка без агента.

Подключение к агенту: этот файл — в `src/` агента, запускающий файл `text-tools-mcp` — в `bin/`,
шесть строк — в `recipes/ai4science.yaml` (см. ASSIGNMENT.md, шаг 2).
Зависимости: пакет `mcp` (стоит в окружении учебного агента) и стандартная библиотека.

Проверка без агента:  python text_tools_mcp.py --selftest
Вызов из командной строки: python text_tools_mcp.py --lint paper/limitations.md
"""
from __future__ import annotations

import json
import re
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

mcp = FastMCP("text-tools")

# шаблон (регулярное выражение, без учёта регистра) -> замечание
RULES: list[tuple[str, str]] = [
    (r"\bимплемент\w+", "подстрочный перевод: «реализация», «реализовать»"),
    (r"\bвалидир\w+", "подстрочный перевод: «проверить»"),
    (r"\bв терминах\b", "калька: «через»"),
    (r"\bв рамках данной\b", "канцелярит: «в работе»"),
    (r"\bна \w+ной основе\b", "калька: наречие («ежедневно», «постоянно»)"),
    (r"\bадрес(ует|овать|уем) (проблем|задач)\w*", "калька: «решать задачу»"),
    (r"\bважно (отметить|подчеркнуть)\b", "подводка: убрать, оставить утверждение"),
    (r"\bстоит (отметить|подчеркнуть)\b", "подводка: убрать, оставить утверждение"),
    (r"\bкак известно\b", "подводка: дать ссылку или убрать"),
    (r"\bдавайте\b", "обращение к читателю: убрать"),
    (r"\bиграет (ключевую|важную) роль\b", "штамп: назвать, что именно определяет"),
    (r"\b(мощн|элегантн|революционн|впечатляющ)\w+", "оценочное слово: заменить фактом или числом"),
    (r"\bэто не просто\b|\bне только\b.{0,60}\bно и\b", "оборот-разворот: сформулировать утверждение прямо"),
    (r"\bмы (покажем|продемонстрируем|рассмотрим)\b", "обещание вместо результата: сказать, что получено"),
    (r"[?!]\s*$", "риторический вопрос или восклицание"),
]


def lint(text: str, extra: list[tuple[str, str]] | None = None) -> list[dict]:
    """Замечания к тексту: номер строки, найденный оборот, что с ним делать."""
    found = []
    for number, line in enumerate(text.splitlines(), start=1):
        if line.lstrip().startswith(("%", "```", "|", "#")):      # комментарии, код, таблицы, заголовки
            continue
        for pattern, note in RULES + (extra or []):
            for m in re.finditer(pattern, line, flags=re.IGNORECASE):
                found.append({"line": number, "text": m.group(0), "note": note})
    return found


@mcp.tool()
def text_lint(path: str, max_findings: int = 50) -> str:
    """Проверить текст статьи или отчёта на обороты, недопустимые в академическом русском:
    подстрочный перевод с английского, штампы, подводки, оценочные слова, риторические вопросы.
    Вызывать перед сдачей любого раздела статьи, отчёта или заметки.

    path — путь к файлу .md, .tex или .txt относительно папки проекта.
    max_findings — сколько замечаний вернуть, не больше.
    Возвращает JSON: число замечаний и список {line, text, note}. Только чтение, файл не меняется.
    """
    f = Path(path).expanduser()
    if not f.is_file():
        return json.dumps({"error": f"нет файла {path}"}, ensure_ascii=False)
    found = lint(f.read_text(encoding="utf-8", errors="replace"))
    return json.dumps({"file": path, "findings": len(found), "items": found[:max_findings]}, ensure_ascii=False, indent=1)


def selftest() -> None:
    bad = "Важно отметить, что имплементация играет ключевую роль.\nМетод даёт погрешность 0,3 %.\nЧто это значит?"
    found = lint(bad)
    assert {x["line"] for x in found} == {1, 3}, found
    assert len([x for x in found if x["line"] == 1]) == 3, found
    assert lint("Инварианты проверяются фаззингом.") == []
    print("text_lint: проверки пройдены; пример замечания:", json.dumps(found[0], ensure_ascii=False))


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        selftest()
    elif "--lint" in sys.argv:          # тот же инструмент из командной строки: --lint <файл>
        print(text_lint(sys.argv[sys.argv.index("--lint") + 1]))
    else:
        mcp.run()
