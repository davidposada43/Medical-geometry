"""
anonymize.py
Anonimiza el archivo Data_Entry_2017_v2020.csv:
  - Reemplaza Patient ID por un hash SHA-256
  - Elimina columnas no relevantes para el análisis
  - Filtra solo las imágenes que fueron procesadas
  - Guarda el resultado en anonymized/metadata_anon.csv
"""

import hashlib
import logging
import pandas as pd
from pathlib import Path

# ── Rutas ────────────────────────────────────────────────────────────────────
BASE_DIR      = Path(__file__).resolve().parent.parent
DATA_DIR      = BASE_DIR / "data"
RAW_CSV       = DATA_DIR / "raw" / "Data_Entry_2017_v2020.csv"
PROCESSED_DIR = DATA_DIR / "processed" / "images"
ANON_DIR      = DATA_DIR / "anonymized"
ANON_CSV      = ANON_DIR / "metadata_anon.csv"

# ── Columnas ─────────────────────────────────────────────────────────────────
# Columnas que se conservan para el análisis geométrico
COLUMNS_KEEP = [
    "Image Index",        # nombre del archivo PNG
    "Finding Labels",     # diagnóstico (puede ser múltiple separado por |)
    "Patient Age",        # edad del paciente
    "Patient Sex",        # sexo del paciente
    "View Position",      # posición de la radiografía (PA o AP)
    "OriginalImage[Width",
    "Height]", 
]

# Columnas sensibles que se eliminan
COLUMNS_DROP = [
    "Follow-up #",        # número de seguimiento clínico
    "Patient ID",         # se reemplaza por hash, no se conserva el original
]

# ── Logging ──────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
log = logging.getLogger(__name__)


def hash_id(patient_id: int) -> str:
    """Convierte un Patient ID numérico en un hash SHA-256 de 12 caracteres."""
    return hashlib.sha256(str(patient_id).encode()).hexdigest()[:12]


def anonymize(
    raw_csv: Path    = RAW_CSV,
    processed_dir: Path = PROCESSED_DIR,
    anon_csv: Path   = ANON_CSV,
) -> None:
    """Carga el CSV original, anonimiza y filtra solo imágenes procesadas."""

    # 1. Cargar CSV original
    log.info("Cargando CSV original: %s", raw_csv)
    df = pd.read_csv(raw_csv)
    log.info("  Total de registros en el CSV original: %d", len(df))

    # 2. Filtrar solo imágenes que existen en processed/images/
    processed_files = {f.name for f in processed_dir.glob("*.png")}
    log.info("  Imágenes procesadas encontradas: %d", len(processed_files))

    df = df[df["Image Index"].isin(processed_files)]
    log.info("  Registros tras filtrar por imágenes procesadas: %d", len(df))

    # 3. Hashear Patient ID
    log.info("Anonimizando Patient ID...")
    df["Patient ID Hash"] = df["Patient ID"].apply(hash_id)

    # 4. Conservar solo columnas relevantes + el hash
    columns_final = ["Patient ID Hash"] + COLUMNS_KEEP
    df = df[columns_final]

    # 5. Crear carpeta y guardar CSV anonimizado
    anon_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(anon_csv, index=False)

    log.info("Anonimización completa.")
    log.info("  ✓ Registros guardados : %d", len(df))
    log.info("  ✓ Columnas conservadas: %s", list(df.columns))
    log.info("  ✓ CSV guardado en     : %s", anon_csv)


if __name__ == "__main__":
    anonymize()