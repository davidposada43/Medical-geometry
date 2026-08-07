"""
extract.py
Descomprime los archivos images_001.tar.gz ... images_012.tar.gz
desde raw/images/ hacia processed/images/.
"""

import tarfile
import logging
from pathlib import Path

# ── Rutas ────────────────────────────────────────────────────────────────────
BASE_DIR      = Path(__file__).resolve().parent.parent
DATA_DIR      = BASE_DIR / "data"
RAW_DIR       = DATA_DIR / "raw" / "images"
PROCESSED_DIR = DATA_DIR / "processed" 

# ── Logging ──────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
log = logging.getLogger(__name__)


def extract_all(raw_dir: Path = RAW_DIR, out_dir: Path = PROCESSED_DIR) -> None:
    """Extrae todos los .tar.gz encontrados en raw_dir hacia out_dir."""
 
    out_dir.mkdir(parents=True, exist_ok=True)
 
    archives = sorted(raw_dir.glob("images_*.tar.gz"))
 
    if not archives:
        log.warning("No se encontraron archivos .tar.gz en %s", raw_dir)
        return
 
    log.info("Se encontraron %d archivos para extraer.", len(archives))
 
    for archive in archives:
        log.info("Extrayendo %s ...", archive.name)
        try:
            with tarfile.open(archive, "r:gz") as tar:
                members = []
                for member in tar.getmembers():
                    dest = out_dir / member.name
                    if dest.exists():
                        log.info("  → %s ya existe, omitiendo.", member.name)
                    else:
                        members.append(member)
 
                if not members:
                    log.info("  → %s ya fue extraído anteriormente, omitiendo.", archive.name)
                    continue
 
                tar.extractall(path=out_dir, members=members)
            log.info("  ✓ %s extraído correctamente.", archive.name)
        except tarfile.TarError as e:
            log.error("  ✗ Error al extraer %s: %s", archive.name, e)
 
    total = len(list(out_dir.rglob("*.png")))
    log.info("Extracción completa. Total de imágenes en %s: %d", out_dir, total)


if __name__ == "__main__":
    extract_all()