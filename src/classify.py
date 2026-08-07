"""
classify.py
Organiza las imágenes procesadas en subcarpetas por diagnóstico,
leyendo las etiquetas desde el CSV anonimizado.

Estructura resultante:
    classified/
        No_Finding/
        Pneumonia/
        Effusion/
        ...
"""

import logging
import shutil
import pandas as pd
from pathlib import Path

# ── Rutas ────────────────────────────────────────────────────────────────────
BASE_DIR      = Path(__file__).resolve().parent.parent
DATA_DIR      = BASE_DIR / "data"
ANON_CSV      = DATA_DIR / "anonymized" / "metadata_anon.csv"
PROCESSED_DIR = DATA_DIR / "processed" / "images"
CLASSIFIED_DIR = DATA_DIR / "classified"

# ── Logging ──────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
log = logging.getLogger(__name__)


def classify(
    anon_csv: Path       = ANON_CSV,
    processed_dir: Path  = PROCESSED_DIR,
    classified_dir: Path = CLASSIFIED_DIR,
) -> None:
    """
    Lee el CSV anonimizado y copia cada imagen a la carpeta
    correspondiente a su primer diagnóstico.
    """

    # 1. Cargar CSV anonimizado
    log.info("Cargando CSV anonimizado: %s", anon_csv)
    df = pd.read_csv(anon_csv)
    log.info("  Registros cargados: %d", len(df))

    # 2. Obtener todas las etiquetas únicas y crear carpetas
    all_labels = set()
    for labels in df["Finding Labels"]:
        for label in labels.split("|"):
            all_labels.add(label.strip().replace(" ", "_"))

    log.info("  Diagnósticos encontrados: %s", sorted(all_labels))

    for label in all_labels:
        (classified_dir / label).mkdir(parents=True, exist_ok=True)

    # 3. Copiar cada imagen a la carpeta de su primer diagnóstico
    ok_count    = 0
    skip_count  = 0
    error_count = 0

    for _, row in df.iterrows():
        img_name = row["Image Index"]
        # Tomar solo el primer diagnóstico cuando hay múltiples
        first_label = row["Finding Labels"].split("|")[0].strip().replace(" ", "_")

        src = processed_dir / img_name
        dst = classified_dir / first_label / img_name

        # Saltar si ya fue clasificada
        if dst.exists():
            skip_count += 1
            continue

        if not src.exists():
            log.warning("  ✗ Imagen no encontrada: %s", img_name)
            error_count += 1
            continue

        try:
            shutil.copy2(src, dst)
            ok_count += 1
        except Exception as e:
            log.error("  ✗ Error copiando %s: %s", img_name, e)
            error_count += 1

    log.info("Clasificación completa.")
    log.info("  ✓ Clasificadas  : %d", ok_count)
    log.info("  → Ya existían   : %d", skip_count)
    log.info("  ✗ Con error     : %d", error_count)


if __name__ == "__main__":
    classify()