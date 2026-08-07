"""
main.py
Orquestador del pipeline completo. Ejecuta todas las etapas en orden:

  Pipeline NIH ChestX-ray (radiografías 2D):
    1. extract    — descomprime los .tar.gz
    2. preprocess — estandariza imágenes a 224x224 grayscale
    3. anonymize  — hashea Patient IDs y limpia el CSV
    4. classify   — organiza imágenes por diagnóstico
    5. bot        — análisis geométrico para 3 dispositivos

  Pipeline Fémur TotalSegmentator MRI (volúmenes 3D):
    6. extract_mri — descomprime el .zip del dataset
    7. read_mri    — extrae cortes axial/sagital/coronal
    8. borders     — detecta fronteras del fémur en cortes axiales
    9. axis        — detecta eje del fémur en cortes sagitales y coronales
   10. bot_mri     — automatiza el análisis para 3 dispositivos

Uso:
    python main.py                        # ejecuta todo el pipeline
    python main.py --desde extract        # empieza desde una etapa específica
    python main.py --hasta bot            # para en una etapa específica
    python main.py --pipeline nih         # solo pipeline NIH
    python main.py --pipeline femur       # solo pipeline fémur
"""

import logging
import argparse
import sys
from pathlib import Path

# Agregar src/ al path para importar los módulos
sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from extract     import extract_all
from preprocess  import preprocess_all
from anonymize   import anonymize
from classify    import classify
from bot         import run_bot
from extract_mri import extract_mri
from read_mri    import read_all
from femur_borders import detect_borders
from femur_axis  import detect_axis_all
from bot_mri     import run_bot as run_bot_mri

# ── Logging ──────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
log = logging.getLogger(__name__)

# ── Etapas del pipeline ───────────────────────────────────────────────────────
ETAPAS_NIH = ["extract", "preprocess", "anonymize", "classify", "bot"]
ETAPAS_FEMUR = ["extract_mri", "read_mri", "borders", "axis", "bot_mri"]
ETAPAS_TODAS = ETAPAS_NIH + ETAPAS_FEMUR


def run_pipeline(desde: str = "extract", hasta: str = "bot_mri") -> None:
    """Ejecuta el pipeline desde una etapa hasta otra."""

    idx_desde = ETAPAS_TODAS.index(desde)
    idx_hasta = ETAPAS_TODAS.index(hasta)
    etapas_a_correr = ETAPAS_TODAS[idx_desde: idx_hasta + 1]

    log.info("╔══════════════════════════════════════════════╗")
    log.info("║         MedGeo Pipeline                      ║")
    log.info("╠══════════════════════════════════════════════╣")
    log.info("║  Etapas: %-36s║", " → ".join(etapas_a_correr))
    log.info("╚══════════════════════════════════════════════╝")

    for etapa in etapas_a_correr:

        log.info("")
        log.info("┌─────────────────────────────────────────────")
        log.info("│ Etapa: %s", etapa.upper())
        log.info("└─────────────────────────────────────────────")

        try:
            if etapa == "extract":
                extract_all()
            elif etapa == "preprocess":
                preprocess_all()
            elif etapa == "anonymize":
                anonymize()
            elif etapa == "classify":
                classify()
            elif etapa == "bot":
                run_bot()
            elif etapa == "extract_mri":
                extract_mri()
            elif etapa == "read_mri":
                read_all()
            elif etapa == "borders":
                detect_borders()
            elif etapa == "axis":
                detect_axis_all()
            elif etapa == "bot_mri":
                run_bot_mri()

            log.info("✓ Etapa '%s' completada.", etapa)

        except Exception as e:
            log.error("✗ Error en etapa '%s': %s", etapa, e)
            log.error("  Reinicia desde aquí con: python main.py --desde %s", etapa)
            sys.exit(1)

    log.info("")
    log.info("╔══════════════════════════════════════════════╗")
    log.info("║  Pipeline completado exitosamente  ✓         ║")
    log.info("╚══════════════════════════════════════════════╝")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="MedGeo Pipeline")
    parser.add_argument(
        "--desde",
        choices=ETAPAS_TODAS,
        default="extract",
        help="Etapa desde la que iniciar (default: extract)",
    )
    parser.add_argument(
        "--hasta",
        choices=ETAPAS_TODAS,
        default="bot_mri",
        help="Etapa en la que detener (default: bot_mri)",
    )
    parser.add_argument(
        "--pipeline",
        choices=["nih", "femur"],
        default=None,
        help="Ejecutar solo un pipeline: 'nih' o 'femur'",
    )
    args = parser.parse_args()

    # Si se especifica --pipeline, sobreescribe desde/hasta
    if args.pipeline == "nih":
        args.desde = "extract"
        args.hasta = "bot"
    elif args.pipeline == "femur":
        args.desde = "extract_mri"
        args.hasta = "bot_mri"

    if ETAPAS_TODAS.index(args.desde) > ETAPAS_TODAS.index(args.hasta):
        log.error("'--desde' debe ser anterior a '--hasta'")
        sys.exit(1)

    run_pipeline(desde=args.desde, hasta=args.hasta)