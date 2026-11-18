@echo off
for %%P in (
  D:\vibe\pathlm\.tmp\ouro-venv310-cu128\Scripts\python.exe
  D:\vibe\pathlm\.scratch\2026-11-12-runtime\venv310\Scripts\python.exe
  D:\vibe\pathlm\.scratch\2026-11-13-gpu-resume\venv310-cu128\Scripts\python.exe
  D:\vibe\pathlm\.scratch\2026-11-12-runtime\venv\Scripts\python.exe
) do (
  if exist "%%P" (
    echo === %%P
    "%%P" -c "import importlib.util as u; print('torch', bool(u.find_spec('torch'))); print('transformers', bool(u.find_spec('transformers')))" 2>&1
  ) else (
    echo === MISSING %%P
  )
)
