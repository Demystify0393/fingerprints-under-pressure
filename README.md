# Fingerprints Under Pressure

**Generator Transfer and Degradation Family-Specific Fragility of Classical Families for Detecting Diffusion-era AI-Generated Images**

## 1. Project description

This project asks whether classical forensic features - the measurements image forensics used before deep learning - can still separate
diffusion-era AI-generated images from real photographs, and, more importantly, where they break. It quantifies signal in three classical families (spectral, residual, colour), measures how much of that signal transfers to generators
the detector never saw during training, and locates each family's failure point along a controlled degradation ladder. A control lens ("cold-start"), trained only on older GAN-era data from disjoint categories,
certifies the whole protocol. Every stage writes a hash-stamped version receipt consumed and verified by the next stage, and the full chain was run twice with byte-identical results.

## 2. Research objective (image-processing problem)

**Problem:** binary classification of real photographs vs. diffusion-generated images from pixels alone. Three research questions:

1. **RQ1 - Signal:** How much signal does each family carry at a format-matched
   anchor (256×256, JPEG QF95 applied to every image), relative to a combined
   comparator using all 94 features?
2. **RQ2 - Transfer:** How much signal survives on generators excluded from training
   (leave-one-generator-out, 24 refits)?
3. **RQ3 - Robustness:** Along a 13-condition degradation ladder
   (JPEG q85 -> q30, blur σ1 -> 4, resize f0.85 -> 0.3), where does each lens first
   fail, under a pre-registered breakpoint rule (Δ > 0.10 vs. its own anchor)?

## 3. Repository Structure
- `scripts/` - all application source code
- `outputs/` - Outputs from each script defined in its own clearly labeled directory 
- `data/` - Stores datasets used by the project, though not included due to size

## 4. Software and dependencies

- Python **3.12+**
- `numpy`, `Pillow`, `scikit-learn`, `scikit-image`, `imagehash`, `matplotlib`
- For exact versions, see `requirements.txt` (generated with `pip freeze`).
- This project is version-sensitive - each stage's hash receipt embeds library versions, so matching pins reproduce the exact hashes.

## 5. Installation

```bash
git clone https://github.com/EDIT-ME-USERNAME/fingerprints-under-pressure.git
cd fingerprints-under-pressure
python -m venv .venv
source .venv/bin/activate # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## 6. Data source, location, and format

Two datasets are used. Neither is redistributed in this repository (size and license). Place them exactly where `config.py` expects.

## 1. Tiny GenImage  ->  data/unbiased-tiny-genimage/
Download: https://www.kaggle.com/datasets/cartografia/unbiased-tiny-genimage#
Unpack so these folders sit directly inside `data/unbiased-tiny-genimage/`:
  - ADM/ 
  - glide/ 
  - Midjourney/ 
  - stable_diffusion_v_1_5/ 
  - VQDM/ 
  - wukong/ 
  - Nature/ 
  - (BigGAN will be present; `dataset_finalization.py` skips it by roster and records the skip in its version receipt.)

## 2. CNNDetection training set (cold-start substrate)  ->  data/cnndetection-train/
Source: https://github.com/PeterWang512/CNNDetection
- Use `dataset/train/download_trainset.sh` from that repo, or the HuggingFace mirror it links. 
- Extract only the categories airplane, bicycle, bird - each must contain `0_real/` and `1_fake/` subfolders. `dataset_finalization.py` caps each (category, class) cell at `COLDSTART_CELL_CAP = 2000` with a seeded shuffle.


- **Tiny GenImage** (evaluation dataset):
  - Six diffusion generators (ADM, Midjourney, VQDM, glide, SD v1.5, wukong), 2,500 fakes each, plus the Nature real class. Unpack to `data/unbiased-tiny-genimage/`.

- **CNNDetection training set** (cold-start substrate):
  - Only airplane/bicycle/bird categories, each with `0_real/` and `1_fake/`. Unpack to `data/cnndetection-train/`.
- The dataset creation stage scans about 127k files and assembles a deduplicated, format-normalized dataset of about 33k images with hash receipts. Dedup runs at three scopes (within class, across classes, across datasets, phash64, Hamming <= 4).

## 7. Running the code

Run the seven stages **in this order** (each writes a frozen artifact that the next stage verifies):

```bash
python scripts/dataset_finalization.py   # 1. Deduplication and substrate cap -> outputs/finalized_data
python scripts/dataset_splits.py         # 2. Splits and LOGO folds -> outputs/splits
python scripts/create_anchor.py          # 3. Anchor images -> outputs/anchor_images
python scripts/features.py               # 4. Feature bank -> outputs/features
python scripts/lenses.py                 # 5. Lenses and LOGO refits -> outputs/lenses
python scripts/breakpoints.py            # 6. Curves and breakpoints -> outputs/breakpoints
python scripts/final_figs.py             # 7. Figures
```

**Freeze protection:** every script refuses to overwrite its frozen output - a full re-run means deleting the
matching `outputs/<stage>/` directory first. This is intentional: it stops accidental edits to artifacts downstream stages have already hash-verified.

### Important inputs, outputs, and parameters

| Parameter | Value (`config.py`) | Meaning |
|---|---|---|
| Anchor format | 256×256 center-crop, JPEG QF95 (4:4:4) | applied to every image, both classes - file format cannot separate classes |
| Feature families | spectral 66, residual 15, colour 13 | 94 features per condition-row |
| Dedup | phash64, Hamming ≤ 4, three scopes | within class / across classes / across datasets |
| Splits | 70/10/20 | frozen, LOGO fold table derived from it |
| Model | StandardScaler -> L2 logistic (C=1.0, lbfgs) | identical model class for every lens |
| Cold-start substrate | CNNDetection airplane/bicycle/bird, cell cap 2000 | zero exposure to evaluated generators or categories |
| Ladder | JPEG q85 -> q30, blur σ1 -> 4, resize f0.85 -> 0.3 | 12 doses + anchor = 13 conditions, paired (same files at every rung) |
| Breakpoint rule | first rung with Δ > 0.10 below the lens's own anchor | fixed before the stage ran |

**Key outputs:** 
- `outputs/lenses/lenses_auc.csv` (anchor AUC grid) 
- `outputs/breakpoints/breakpoints_curves.csv`, breakpoint table (robustness) 
- `outputs/*/*_version.txt` (the hash chain) 
- `writeup_f*.png` (figures)

## 8. Example output (expected result)

| Lens | Anchor AUC | SE | Note |
|---|---|---|---|
| Combined (94) | 0.8791 | ±0.0061 | Comparator - ceiling of this basis |
| Spectrum (66) | 0.8122 | ±0.0072 | Strongest classical family |
| Residual (15) | 0.7855 | ±0.0083 | 0.027 behind spectrum |
| Colour (13) | 0.6114 | ±0.0093 | Weak, clearly above chance |
| Cold-start (94) | 0.5157 | ±0.0104 | Chance, as designed |

## 9. Known limitations and special considerations

- One evaluation dataset (the Tiny GenImage repack), the official GenImage subsets were not used.
- Frozen 94-feature classical basis; no deep learning solutions tested, and no published learned baselines were run (their training dataset is repurposed as the cold-start substrate).
- Degradations are applied singly - no combined conditions (ex. JPEG after resize).
- Colour and cold-start have near-chance anchors: no breakpoint for them due to such low signal.
