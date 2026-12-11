# ============================================================
#  P20 Plant Segmentation - ONE-TIME SETUP SCRIPT
#  Run this in PowerShell as: .\SETUP.ps1
# ============================================================

Write-Host ""
Write-Host "=========================================" -ForegroundColor Cyan
Write-Host "  P20 Plant Segmentation - Project Setup" -ForegroundColor Cyan
Write-Host "=========================================" -ForegroundColor Cyan
Write-Host ""

# --- 1. Define project root ---
$PROJECT_ROOT = "C:\Users\ameed\Downloads\P20_PlantSegmentation"

# --- 2. Create folder structure ---
Write-Host "[1/6] Creating folder structure..." -ForegroundColor Yellow

$folders = @(
    "$PROJECT_ROOT",
    "$PROJECT_ROOT\data",
    "$PROJECT_ROOT\notebooks",
    "$PROJECT_ROOT\scripts",
    "$PROJECT_ROOT\output\euclidean",
    "$PROJECT_ROOT\output\seed_based"
)

foreach ($folder in $folders) {
    if (-not (Test-Path $folder)) {
        New-Item -ItemType Directory -Path $folder -Force | Out-Null
        Write-Host "   Created: $folder" -ForegroundColor Green
    } else {
        Write-Host "   Exists:  $folder" -ForegroundColor DarkGray
    }
}

# --- 3. Create virtual environment using Python 3.11.9 ---
Write-Host ""
Write-Host "[2/6] Creating Python 3.11.9 virtual environment..." -ForegroundColor Yellow

$VENV_PATH = "$PROJECT_ROOT\.venv"

# Try to find Python 3.11
$python = $null
$candidates = @("py", "python3.11", "python")

foreach ($cmd in $candidates) {
    try {
        $ver = & $cmd --version 2>&1
        if ($ver -match "3\.11") {
            $python = $cmd
            Write-Host "   Found: $cmd -> $ver" -ForegroundColor Green
            break
        }
    } catch {}
}

if (-not $python) {
    Write-Host "   ERROR: Python 3.11 not found. Please install it from python.org" -ForegroundColor Red
    exit 1
}

if (-not (Test-Path $VENV_PATH)) {
    & $python -m venv $VENV_PATH
    Write-Host "   Virtual environment created at $VENV_PATH" -ForegroundColor Green
} else {
    Write-Host "   Virtual environment already exists." -ForegroundColor DarkGray
}

# --- 4. Activate venv and install dependencies ---
Write-Host ""
Write-Host "[3/6] Installing dependencies (this may take 2-5 minutes)..." -ForegroundColor Yellow

$PIP = "$VENV_PATH\Scripts\pip.exe"
$PYTHON_VENV = "$VENV_PATH\Scripts\python.exe"

# Upgrade pip first
& $PIP install --upgrade pip --quiet

$packages = @(
    "open3d",
    "laspy",
    "lazrs",
    "numpy",
    "pandas",
    "matplotlib",
    "scipy",
    "scikit-learn",
    "jupyterlab",
    "ipykernel",
    "tqdm",
    "seaborn"
)

foreach ($pkg in $packages) {
    Write-Host "   Installing $pkg ..." -ForegroundColor DarkCyan
    & $PIP install $pkg --quiet
}

Write-Host "   All packages installed!" -ForegroundColor Green

# --- 5. Register Jupyter kernel ---
Write-Host ""
Write-Host "[4/6] Registering Jupyter kernel..." -ForegroundColor Yellow
& $PYTHON_VENV -m ipykernel install --user --name p20_plant_seg --display-name "P20 Plant Segmentation (3.11)"
Write-Host "   Kernel registered: 'P20 Plant Segmentation (3.11)'" -ForegroundColor Green

# --- 6. Git init ---
Write-Host ""
Write-Host "[5/6] Initializing Git repository..." -ForegroundColor Yellow

Set-Location $PROJECT_ROOT

if (-not (Test-Path "$PROJECT_ROOT\.git")) {
    git init
    Write-Host "   Git repository initialized." -ForegroundColor Green
} else {
    Write-Host "   Git already initialized." -ForegroundColor DarkGray
}

# Create .gitignore
$gitignore = @"
# Virtual environment
.venv/

# Data files (too large for git)
data/*.ply
data/*.las
data/*.laz
data/*.pcd

# Output files
output/

# Jupyter checkpoints
.ipynb_checkpoints/

# Python cache
__pycache__/
*.pyc
*.pyo

# VS Code
.vscode/

# OS
.DS_Store
Thumbs.db
"@

$gitignore | Out-File -FilePath "$PROJECT_ROOT\.gitignore" -Encoding UTF8
Write-Host "   .gitignore created." -ForegroundColor Green

git add .
git commit -m "Initial project setup: P20 Plant Segmentation"
Write-Host "   Initial git commit done." -ForegroundColor Green

# --- 7. Final instructions ---
Write-Host ""
Write-Host "[6/6] Setup Complete!" -ForegroundColor Green
Write-Host ""
Write-Host "=========================================" -ForegroundColor Cyan
Write-Host "  NEXT STEPS" -ForegroundColor Cyan
Write-Host "=========================================" -ForegroundColor Cyan
Write-Host ""
Write-Host "  1. Copy your .ply file into:" -ForegroundColor White
Write-Host "     $PROJECT_ROOT\data\" -ForegroundColor Yellow
Write-Host ""
Write-Host "  2. Activate the virtual environment:" -ForegroundColor White
Write-Host "     $VENV_PATH\Scripts\Activate.ps1" -ForegroundColor Yellow
Write-Host ""
Write-Host "  3. Launch Jupyter Lab:" -ForegroundColor White
Write-Host "     jupyter lab" -ForegroundColor Yellow
Write-Host ""
Write-Host "  4. Open the notebook:" -ForegroundColor White
Write-Host "     notebooks\P20_Explore.ipynb" -ForegroundColor Yellow
Write-Host ""
Write-Host "  5. Run scripts:" -ForegroundColor White
Write-Host "     python scripts\01_load_visualize.py" -ForegroundColor Yellow
Write-Host "     python scripts\02_euclidean_clustering.py" -ForegroundColor Yellow
Write-Host "     python scripts\03_seed_based_segmentation.py" -ForegroundColor Yellow
Write-Host ""
Write-Host "=========================================" -ForegroundColor Cyan
