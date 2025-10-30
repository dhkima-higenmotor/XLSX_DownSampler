@echo off
call .venv\Scripts\activate
call uv run XLSX_DownSampler.py
REM pause