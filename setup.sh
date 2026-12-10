#!/usr/bin/env bash
# Autor: Braian Desía (a1804) — Trabajo final, Análisis de Series de Tiempo I (CEIA-UBA)
# -----------------------------------------------------------------------------
# setup.sh — Inicializa el entorno del proyecto AVGO vs. MRVL (idempotente).
#
#   1. Crea .venv/ en la raíz del proyecto (si no existe).
#   2. Instala las dependencias fijadas de requirements.txt.
#   3. Registra el kernel de Jupyter "avgo-mrvl" vinculado a .venv.
#   4. Crea la estructura de carpetas de datos, salidas y auditorías.
#
# Uso:
#   bash setup.sh              # prepara el entorno
#   bash setup.sh --run        # además ejecuta el pipeline y los notebooks
#
# Funciona en Linux/macOS y en Windows (Git Bash), donde el ejecutable del
# entorno vive en .venv/Scripts en lugar de .venv/bin.
# -----------------------------------------------------------------------------
set -euo pipefail
export PYDEVD_DISABLE_FILE_VALIDATION=1

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$PROJECT_ROOT"

VENV_DIR=".venv"
KERNEL_NAME="avgo-mrvl"
KERNEL_DISPLAY="Python (.venv AVGO-MRVL)"

# --- 1. Intérprete base ------------------------------------------------------
# En Windows, "python3" puede ser el alias de Microsoft Store que no ejecuta
# nada; por eso se verifica que cada candidato realmente funcione.
find_python() {
  for cand in python3 python "py -3"; do
    if $cand -c "import sys; assert sys.version_info >= (3, 10)" >/dev/null 2>&1; then
      echo "$cand"
      return 0
    fi
  done
  return 1
}

if ! BASE_PY="$(find_python)"; then
  echo "[setup] ERROR: se requiere Python >= 3.10 (python3 / python / py -3)." >&2
  exit 1
fi
echo "[setup] Intérprete base: $BASE_PY ($($BASE_PY --version 2>&1))"

# --- 2. Entorno virtual ------------------------------------------------------
if [ ! -d "$VENV_DIR" ]; then
  echo "[setup] Creando entorno virtual en $VENV_DIR ..."
  $BASE_PY -m venv "$VENV_DIR"
else
  echo "[setup] $VENV_DIR ya existe; se reutiliza."
fi

if [ -f "$VENV_DIR/bin/activate" ]; then
  # shellcheck disable=SC1091
  source "$VENV_DIR/bin/activate"
  VENV_PY="$VENV_DIR/bin/python"
elif [ -f "$VENV_DIR/Scripts/activate" ]; then
  # shellcheck disable=SC1091
  source "$VENV_DIR/Scripts/activate"
  VENV_PY="$VENV_DIR/Scripts/python.exe"
else
  echo "[setup] ERROR: no se encontró el script de activación en $VENV_DIR." >&2
  exit 1
fi
echo "[setup] Python del entorno: $("$VENV_PY" --version 2>&1)"

# --- 3. Dependencias -----------------------------------------------------------
"$VENV_PY" -m pip install --upgrade pip --quiet
"$VENV_PY" -m pip install -r requirements.txt --quiet
echo "[setup] Dependencias instaladas."

# --- 4. Kernel de Jupyter ------------------------------------------------------
"$VENV_PY" -m ipykernel install --user --name "$KERNEL_NAME" --display-name "$KERNEL_DISPLAY" >/dev/null
echo "[setup] Kernel registrado: $KERNEL_NAME ($KERNEL_DISPLAY)."

# --- 5. Estructura de carpetas -------------------------------------------------
mkdir -p data/raw data/processed outputs/figures outputs/tables notebooks src reviewers/archive
echo "[setup] Estructura de carpetas verificada."

# --- 6. Ejecución opcional ------------------------------------------------------
if [ "${1:-}" = "--run" ]; then
  echo "[setup] Ejecutando pipeline completo ..."
  "$VENV_PY" -m src.pipeline
  echo "[setup] Ejecutando notebooks ..."
  for nb in notebooks/01_eda_and_spread.ipynb notebooks/02_models_and_mc.ipynb notebooks/03_evaluation_and_viz.ipynb; do
    "$VENV_PY" -m nbconvert --to notebook --execute --inplace \
      --ExecutePreprocessor.kernel_name="$KERNEL_NAME" \
      --ExecutePreprocessor.timeout=1200 "$nb"
  done
fi

echo "[setup] Listo. Activar con: source $VENV_DIR/bin/activate  (Windows: source $VENV_DIR/Scripts/activate)"
