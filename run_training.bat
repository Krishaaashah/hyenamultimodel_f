@echo off
echo Starting GPU training for Hyena Image Captioning...
echo.

echo Step 1: Testing GPU components...
python gpu_ready_test.py
if errorlevel 1 (
    echo GPU test failed!
    pause
    exit /b 1
)

echo.
echo Step 2: Testing model components...
python test_components.py
if errorlevel 1 (
    echo Component test failed!
    pause
    exit /b 1
)

echo.
echo Step 3: Starting actual training...
python windows_gpu_train.py --epochs 2 --batch_size 16 --subset 500
if errorlevel 1 (
    echo Training failed!
    pause
    exit /b 1
)

echo.
echo Training completed successfully!
echo Check for hyena_checkpoint_epoch_2.pth file
pause