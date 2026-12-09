@echo off
setlocal
set "python_exe=D:\dev\conda\python.exe"
if not exist "%python_exe%" set "python_exe=python"
set "interactive="

if /i "%~1"=="quick" goto quick
if /i "%~1"=="train" goto train
if not "%~1"=="" (
    echo Usage: %~nx0 [quick or train]
    exit /b 2
)

set "interactive=1"
echo ShapeNetPart
echo 1. Quick check ^(1 epoch, 2 batches per stage^)
echo 2. Full training ^(default settings^)
choice /c 12 /n /m "Choose 1 or 2: "
if errorlevel 3 exit /b 2
if errorlevel 2 goto train
if not errorlevel 1 exit /b 2

:quick
set "train_options=--epochs 1 --batch-size 4 --max-batches 2"
set "eval_options=--batch-size 4 --max-batches 2"
goto run

:train
set "train_options="
set "eval_options="

:run
set "run_stamp="
for /f %%T in ('powershell.exe -NoProfile -NonInteractive -Command "Get-Date -Format yyyyMMdd-HHmmss-fff"') do set "run_stamp=%%T"
if not defined run_stamp (
    echo Could not create a run directory name.
    exit /b 1
)
set "run_path=%~dp0runs\pointnet\%run_stamp%"
set "checkpoint=%run_path%\checkpoints\best_model.pth"
set "entry=%~dp0run.py"

echo Run directory: "%run_path%"
"%python_exe%" -B "%entry%" train --run-dir "%run_path%" %train_options% || goto failed
"%python_exe%" -B "%entry%" validate --checkpoint "%checkpoint%" %eval_options% || goto failed
"%python_exe%" -B "%entry%" test --checkpoint "%checkpoint%" %eval_options% || goto failed

echo Finished. Best checkpoint: "%checkpoint%"
if defined interactive pause
exit /b 0

:failed
set "exit_code=%errorlevel%"
echo Run failed. See the error above.
if defined interactive pause
exit /b %exit_code%
