# LiTS Dataset Overview

**Liver Tumor Segmentation Benchmark** — 3D CT semantic segmentation of liver and liver tumors.

---

## Dataset Summary

| Property | Value |
|----------|-------|
| Training cases | 131 |
| Test cases | 70 |
| Modality | CT |
| Format | NIfTI (`.nii`, uncompressed) |

---

## Directory Structure

```
lits/
├── media/
│   └── nas/01_Datasets/CT/LITS/
│       └── Training Batch 1/          # 28 cases (0-27)
│           ├── volume-0.nii
│           ├── segmentation-0.nii
│           ├── volume-27.nii
│           └── segmentation-27.nii
└── media 2/
    └── nas/01_Datasets/CT/LITS/
        └── Training Batch 2/          # 103 cases (28-130)
            ├── volume-28.nii
            ├── segmentation-28.nii
            ├── volume-130.nii
            └── segmentation-130.nii
```

---

## Filename Conventions

| File | Pattern | Description |
|------|---------|-------------|
| CT volume | `volume-{N}.nii` | Single volume per case |
| Segmentation | `segmentation-{N}.nii` | Single segmentation per case |

**Pairing:** `volume-{N}.nii` and `segmentation-{N}.nii` share the same index N.

---

## Label Structure

| Value | Structure |
|-------|-----------|
| 0 | Background |
| 1 | Liver |
| 2 | Lesion (liver tumor) |

- **Shape:** Same as corresponding volume
- Use `labels_to_keep: [2]` for lesion-only extraction

---

## Batch Layout

| Batch | Path | Indices | Cases |
|-------|------|---------|-------|
| Training Batch 1 | `media/.../Training Batch 1/` | 0–27 | 28 |
| Training Batch 2 | `media 2/.../Training Batch 2/` | 28–130 | 103 |

---

## Preprocessing Notes

- **Volume path:** `{batch_dir}/volume-{N}.nii`
- **Segmentation path:** `{batch_dir}/segmentation-{N}.nii`
- Volumes and segmentations are in the same folder per batch
- No part-file merging; one volume and one segmentation per case
- Use `labels_to_keep: [2]` for tumor-only output

---

## References

- Bilic et al., "The Liver Tumor Segmentation Benchmark (LiTS)", Medical Image Analysis (2023)
- [LiTS Challenge](https://competitions.codalab.org/competitions/17094)
