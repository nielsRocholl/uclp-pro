# KiTS23 Dataset Overview

**2023 Kidney and Kidney Tumor Segmentation Challenge** — 3D CT semantic segmentation of kidneys, renal tumors, and renal cysts.

---

## Dataset Summary

| Property | Value |
|----------|-------|
| Total cases | 599 (489 train, 110 test) |
| Modality | Contrast-enhanced CT (corticomedullary or nephrogenic phase) |
| Format | NIfTI-1 (`.nii.gz`) |
| License | CC BY-NC-SA 4.0 |

---

## Directory Structure

```
kits23/
├── dataset/
│   ├── case_00000/
│   │   ├── imaging.nii.gz       # CT volume
│   │   ├── segmentation.nii.gz  # Ground-truth labels
│   │   └── instances/           # Per-structure, per-annotator binary masks
│   │       ├── kidney_instance-N_annotation-M.nii.gz
│   │       ├── tumor_instance-N_annotation-M.nii.gz
│   │       └── cyst_instance-N_annotation-M.nii.gz
│   ├── case_00001/
│   ├── ...
│   ├── case_00588/
│   └── kits23.json              # Clinical metadata (JSON array)
├── kits23/                      # Python package (download, evaluation)
│   ├── configuration/labels.py  # Label definitions
│   └── annotation/
└── README.md
```

---

## Filename Conventions

| File | Pattern | Description |
|------|---------|-------------|
| CT image | `imaging.nii.gz` | Single fixed name per case |
| Segmentation | `segmentation.nii.gz` | Single fixed name per case |
| Instance masks | `{region}_instance-{N}_annotation-{M}.nii.gz` | Binary masks per structure instance and annotator |

**Instance mask naming:**
- `region` ∈ `kidney`, `tumor`, `cyst`
- `N` = instance index (1-based)
- `M` = annotator index (1–3)

**Supplemental masks** (rare): `.suppl.{original_name}.nii.gz` — used to add tumor regions to the main segmentation in some cases.

---

## Label Structure

### Main segmentation (`segmentation.nii.gz`)

| Value | Structure |
|-------|-----------|
| 0 | Background |
| 1 | Kidney |
| 2 | Tumor |
| 3 | Cyst |

- **Data type:** `uint8`
- **Aggregation order:** kidney (1) → cyst (3) → tumor (2). Later labels overwrite earlier ones where they overlap.
- **Shape:** Same as corresponding `imaging.nii.gz`

### Instance masks (`instances/`)

- **Values:** 0 or 1 (binary)
- **Content:** One structure instance per annotator
- **Count:** Varies by case (1–2 kidneys, 0–N tumors/cysts; 1–3 annotators per instance)

---

## Hierarchical Evaluation Classes (HECs)

Used for challenge evaluation (Dice + Surface Dice):

| HEC | Labels | Description |
|-----|--------|-------------|
| `tumor` | 2 | Tumor only |
| `mass` | 2, 3 | Tumor + cyst |
| `kidney_and_mass` | 1, 2, 3 | Kidney + tumor + cyst |

---

## Image Specifications

| Property | Range / Notes |
|----------|---------------|
| In-plane size | 512×512 (or up to 512×796) |
| Slice count | 29–1059 (median ~104) |
| Spacing | ~0.39–1.04 mm in-plane, ~5 mm slice thickness |
| Orientation | Inferior–Posterior–Left (I, P, L) |

---

## Metadata (`kits23.json`)

JSON array with one object per case. Fields include:

- **IDs:** `case_id`
- **Demographics:** `gender`, `age_at_nephrectomy`, `bmi`
- **Outcomes:** `vital_status`, `vital_days_after_surgery`, `hospitalization`, `er_visit`, `readmission`
- **Surgery:** `surgery_type`, `surgical_approach`, `surgical_procedure`, `estimated_blood_loss`, `ischemia_time`, `operative_time`
- **Pathology:** `malignant`, `pathology_t_stage`, `pathology_n_stage`, `pathology_m_stage`, `tumor_histologic_subtype`, `tumor_isup_grade`
- **Imaging:** `radiographic_size`, `pathologic_size`
- **Comorbidities:** nested boolean flags
- **eGFR:** `last_preop_egfr`, `first_postop_egfr`, `last_postop_egfr`
- **Risk:** `aua_risk_score`

---

## Semantic Class Definitions (from challenge)

1. **Cyst:** Kidney masses radiologically (or pathologically) determined to be cysts.
2. **Tumor:** Masses on the kidney pre-operatively suspected of being malignant.
3. **Kidney:** All parenchyma and non-adipose tissue within the hilum.

---

## Preprocessing Notes

- **Image path:** `dataset/case_XXXXX/imaging.nii.gz`
- **Segmentation path:** `dataset/case_XXXXX/segmentation.nii.gz`
- Layout differs from KiTS21: images and segmentations are in case folders, not separate `images/` and `segmentations/` trees.
- Spacing and slice count vary; preprocessing should handle variable geometry.
- Submission format: predictions as `.nii.gz` with same shape/affine as source; values 0–3 (background, kidney, tumor, cyst).

---

## References

- [KiTS23 Challenge](https://kits-challenge.org/kits23/)
- [GitHub Repository](https://github.com/neheller/kits23)
- Heller et al., "The KiTS21 Challenge: Automatic segmentation of kidneys, renal tumors, and renal cysts in corticomedullary-phase CT" (arXiv:2307.01984)
