# MedGeo Pipeline

Pipeline de recolección, organización y análisis geométrico de datasets médicos, desarrollado para la materia de Geometría Aplicada.

---

## Descripción

Este proyecto implementa dos pipelines de procesamiento de imágenes médicas:

1. **Pipeline NIH ChestX-ray** — radiografías de tórax 2D (PNG)
2. **Pipeline Fémur TotalSegmentator MRI** — resonancias magnéticas 3D (NIfTI)

Ambos pipelines incluyen recolección, organización, estandarización, anonimización y análisis geométrico optimizado para smartphone, tablet y laptop.

---

## Estructura del proyecto

```
ARCHIVOS-MEDICOS/
├── data/
│   ├── raw/                        ← archivos originales sin modificar
│   │   ├── images/                 ← .tar.gz del NIH ChestX-ray
│   │   ├── Data_Entry_2017_v2020.csv
│   │   ├── train_val_list.txt
│   │   ├── test_list.txt
│   │   └── TotalSegmentator_MRI.zip
│   ├── processed/                  ← radiografías estandarizadas (224×224 px)
│   ├── anonymized/                 ← metadatos con Patient ID hasheado
│   ├── classified/                 ← radiografías organizadas por diagnóstico
│   ├── splits/                     ← particiones train/val/test (opcional)
│   └── femur/                      ← casos MRI extraídos del zip
│       ├── s0001/
│       │   ├── mri.nii.gz
│       │   └── segmentations/
│       │       ├── femur_left.nii.gz
│       │       └── femur_right.nii.gz
│       └── ...
├── src/
│   ├── extract.py                  ← descomprime los .tar.gz del NIH
│   ├── preprocess.py               ← estandariza radiografías
│   ├── anonymize.py                ← anonimiza metadatos
│   ├── classify.py                 ← organiza por diagnóstico
│   ├── split.py                    ← genera particiones (opcional)
│   ├── extractor.py                ← extracción geométrica 2D
│   ├── optimizer.py                ← perfiles por dispositivo
│   ├── bot.py                      ← bot análisis NIH
│   ├── extract_mri.py              ← descomprime el .zip del fémur
│   ├── read_mri.py                 ← extrae cortes axial/sagital/coronal
│   ├── femur_borders.py            ← detecta fronteras del fémur (axial)
│   ├── femur_axis.py               ← detecta eje del fémur (sagital/coronal)
│   └── bot_mri.py                  ← bot análisis fémur
├── outputs/
│   ├── smartphone/                 ← resultados NIH a 64×64 px
│   ├── tablet/                     ← resultados NIH a 128×128 px
│   ├── laptop/                     ← resultados NIH a 224×224 px
│   └── femur/
│       ├── slices/                 ← cortes axial/sagital/coronal por caso
│       ├── borders/                ← contornos del fémur en axial
│       ├── axis/                   ← eje del fémur en sagital y coronal
│       ├── smartphone/             ← resultados fémur a 64×64 px
│       ├── tablet/                 ← resultados fémur a 128×128 px
│       └── laptop/                 ← resultados fémur a 224×224 px
├── main.py                         ← orquestador del pipeline completo
├── requirements.txt
├── setup.py
└── README.md
```

---

## Instalación

```bash
# Clonar el repositorio
git clone <url-del-repositorio>
cd ARCHIVOS-MEDICOS

# Crear entorno virtual
python -m venv .venv
.venv\Scripts\activate      # Windows
source .venv/bin/activate   # Linux/Mac

# Instalar dependencias
pip install -r requirements.txt
pip install -e .
```

---

## Uso

### Opción recomendada — Ejecutar con main.py

```bash
# Pipeline completo (NIH + Fémur)
python main.py

# Solo pipeline NIH
python main.py --pipeline nih

# Solo pipeline Fémur
python main.py --pipeline femur

# Empezar desde una etapa específica
python main.py --desde extract_mri
python main.py --desde borders

# Ejecutar un rango de etapas
python main.py --desde extract_mri --hasta read_mri
```

Etapas disponibles:
```
NIH:   extract → preprocess → anonymize → classify → bot
Fémur: extract_mri → read_mri → borders → axis → bot_mri
```

---

### Opción alternativa — Ejecutar cada script por separado

#### Pipeline NIH ChestX-ray

```bash
python -m src.extract       # descomprime .tar.gz
python -m src.preprocess    # estandariza imágenes
python -m src.anonymize     # anonimiza metadatos
python -m src.classify      # organiza por diagnóstico
python -m src.bot           # análisis geométrico para 3 dispositivos
```

#### Pipeline Fémur TotalSegmentator MRI

```bash
python -m src.extract_mri      # descomprime el .zip
python -m src.read_mri         # extrae cortes axial/sagital/coronal
python -m src.femur_borders    # detecta fronteras en cortes axiales
python -m src.femur_axis       # detecta eje en sagital y coronal
python -m src.bot_mri          # análisis para 3 dispositivos
```

#### Bot con perfil específico

```bash
python -m src.bot     --device smartphone
python -m src.bot_mri --device laptop
```

---

## Características geométricas extraídas

### NIH ChestX-ray (2D)

| Característica | Descripción |
|---|---|
| `area_px` | Área del contorno principal en píxeles |
| `perimeter_px` | Perímetro del contorno principal |
| `circularity` | Qué tan circular es la estructura (1.0 = círculo perfecto) |
| `centroid_x/y` | Centro geométrico de la estructura |
| `bbox_w/h` | Dimensiones del rectángulo mínimo que encierra la estructura |

### Fémur TotalSegmentator MRI (3D)

| Característica | Plano | Descripción |
|---|---|---|
| `area_px` | Axial | Sección transversal del fémur |
| `circularity` | Axial | Circularidad del corte transversal |
| `centroid_x/y` | Axial | Centro de la sección del hueso |
| `angle_deg` | Sagital / Coronal | Ángulo del eje longitudinal del fémur |

---

## Perfiles de dispositivo

| Parámetro | Smartphone | Tablet | Laptop |
|---|---|---|---|
| Resolución | 64×64 px | 128×128 px | 224×224 px |
| Kernel blur | 3 | 5 | 5 |
| Área mínima | 50 px | 100 px | 200 px |
| Tamaño de lote | 50 | 100 | 200 |

---

## Datasets

### NIH ChestX-ray14
- **Fuente:** [NIH Clinical Center](https://nihcc.app.box.com/v/ChestXray-NIHCC)
- **Imágenes:** 112.120 radiografías de tórax (subconjunto de 4.999 usado)
- **Formato:** PNG, 1024×1024 px
- **Licencia:** CC0 (dominio público)

### TotalSegmentator MRI
- **Fuente:** [Zenodo](https://zenodo.org/records/11367005)
- **Imágenes:** 298 resonancias magnéticas con segmentaciones de 56 estructuras
- **Formato:** NIfTI (`.nii.gz`)
- **Licencia:** Libre para uso académico

---

## Nota sobre anonimización

El pipeline aplica una capa adicional de anonimización hasheando los `Patient ID` con SHA-256, siguiendo las buenas prácticas de manejo de datos médicos establecidas por HIPAA y GDPR.