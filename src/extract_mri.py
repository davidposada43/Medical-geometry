"""
extract_mri.py
Extrae el archivo TotalsegmentatorMRI_dataset_v100.zip desde data/raw/
hacia data/femur/, limitando a MAX_CASES casos por espacio en disco.

Estructura resultante:
    data/femur/
        s0001/
            mri.nii.gz
            segmentations/
                femur_left.nii.gz
                femur_right.nii.gz
                ...
        s0002/
        ...
"""

import zipfile
import logging
from pathlib import Path

# ── Rutas ────────────────────────────────────────────────────────────────────
BASE_DIR  = Path(__file__).resolve().parent.parent
DATA_DIR  = BASE_DIR / "data"
ZIP_PATH  = DATA_DIR / "raw" / "TotalsegmentatorMRI_dataset_v100.zip"
FEMUR_DIR = DATA_DIR / "femur"

# ── Parámetros ───────────────────────────────────────────────────────────────
# Limitar casos por espacio en disco.
# Cambiar a None para extraer los 298 casos completos.
MAX_CASES = 100

# ── Logging ──────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
log = logging.getLogger(__name__)


def extract_mri(
    zip_path: Path  = ZIP_PATH,
    femur_dir: Path = FEMUR_DIR,
    max_cases: int  = MAX_CASES,
) -> None:
    """Extrae los primeros max_cases casos del zip hacia femur_dir."""

    if not zip_path.exists():
        raise FileNotFoundError(f"No se encontró el archivo: {zip_path}")

    femur_dir.mkdir(parents=True, exist_ok=True)

    log.info("Abriendo %s ...", zip_path.name)

    with zipfile.ZipFile(zip_path, "r") as zf:
        # Obtener todos los archivos del zip
        all_files = zf.namelist()

        # Identificar los casos disponibles (carpetas s0001, s0002, ...)
        cases = sorted({
            f.split("/")[0]
            for f in all_files
            if f.split("/")[0].startswith("s0")
        })

        if max_cases is not None:
            cases = cases[:max_cases]

        total_cases = len({
            f.split("/")[0]
            for f in all_files
            if f.split("/")[0].startswith("s0")
        })
        log.info("Casos a extraer: %d / %d disponibles", len(cases), total_cases)

        ok_count   = 0
        skip_count = 0

        for case in cases:
            case_dir = femur_dir / case

            # Saltar si ya fue extraído
            if case_dir.exists() and any(case_dir.iterdir()):
                log.info("  → %s ya existe, omitiendo.", case)
                skip_count += 1
                continue

            # Extraer solo los archivos de este caso
            case_files = [f for f in all_files if f.startswith(f"{case}/")]
            for file in case_files:
                zf.extract(file, femur_dir)

            log.info("  ✓ %s extraído.", case)
            ok_count += 1

    log.info("Extracción completa.")
    log.info("  ✓ Extraídos  : %d", ok_count)
    log.info("  → Ya existían: %d", skip_count)
    log.info("  ✓ Casos en   : %s", femur_dir)


if __name__ == "__main__":
    extract_mri()