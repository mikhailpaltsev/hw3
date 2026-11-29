@echo off
rem Запуск сервера MCP text-tools интерпретатором из окружения учебного агента.
set "REPO=%~dp0.."
if exist "%REPO%\.venv\Scripts\python.exe" (
  "%REPO%\.venv\Scripts\python.exe" "%REPO%\src\text_tools_mcp.py" %*
) else (
  python "%REPO%\src\text_tools_mcp.py" %*
)
