@echo off
SETLOCAL ENABLEDELAYEDEXPANSION

REM Имя текстового файла с аргументами
set "filename=prompts.txt"


echo Processing each line of %filename%:

for /f "usebackq delims=" %%a in ("%filename%") do (
    echo %%a
    REM Add your processing logic here for each line
    python311 shortsCreator.py --prompt "%%a"
    timeout /T 1800 >nul
)

endlocal