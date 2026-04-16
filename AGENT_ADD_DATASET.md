# Agent instruction: add a new dataset to UCLP (config + run command)

**Audience:** coding agents helping a human preprocess a **new** CT lesion dataset with [UCLP](README.md).

**Version:** 2026-04 — deliverable is a valid YAML config and one copy-paste shell command. Changing Python is only needed when no registered adapter fits ([escalation](#when-to-stop-and-escalate)).

---

## Mission

1. Confirm **on-disk layout** (images, labels, naming, nesting, phases/raters).
2. Pick the **smallest** working option: an existing adapter from the [registry](#authoritative-adapter-registry); otherwise escalate.
3. Add `configs/<ShortName>/<key>.yaml` using the closest example from [Example configs](#example-configs-in-this-repo).
4. Emit **one** command (repo root = cwd is typical; if not, one line telling the user to `cd` there first):

```bash
python -m uclp.uclp_preprocess --config configs/<path_to_new_config>.yaml
```

Alternate entry (equivalent): `python uclp/uclp_preprocess.py --config <path>`.

**Paths in YAML:** `input_images` / `input_labels` are checked with `Path(...).exists()`. Relative paths resolve against the **process working directory** when the user runs Python (often the repo root), not against the YAML file’s directory.

---

## Read before acting (source order)

| Priority | Path | Why |
|----------|------|-----|
| 1 | [README.md](README.md) | Core keys, `simple_mode`, output layout |
| 2 | [ADAPTERS.md](ADAPTERS.md) | Adapter semantics, directory sketches |
| 3 | [configs/README.md](configs/README.md) | Which examples map to which structures |
| 4 | Nearest example under `configs/` | Copy structure and comments |
| 5 | `uclp/config.py` | Validation (required fields, `input_labels` rules) |
| 6 | `uclp/io_utils.py` → `get_adapter()` | **Authoritative adapter names** |

[ADAPTERS.md](ADAPTERS.md) may omit adapters that exist in code; **registry below is authoritative**.

---

## Authoritative adapter registry

Case-sensitive YAML `adapter:` values. Unknown names fail at runtime.

`default`, `msd`, `mswal`, `same_folder`, `waw_tace`, `worc`, `cect`, `longitudinal_ct`, `longitudinal_ct_test`, `clm`, `uls23`, `lndb`, `kits21`, `kits23`, `lits`, `lidc`, `mct_ltdiag`, `uls_challenge`

**Default if omitted:** `default` (`apply_defaults` in `uclp/config.py`).

---

## Configuration contract

### Always required

- `name` — dataset name (used in nnU-Net-style output folder naming).
- `id` — non-negative integer. **Convention:** avoid reusing an `id` already present under the same `output_dir` (not enforced by validator).
- `input_images` — must exist when the config is loaded.

### Required unless `simple_mode: true`

- `crop_size` — `[x, y, z]` positive integers.
- `num_augmentations` — positive integer.

### `input_labels`

Required **unless** `adapter` is one of:

`same_folder`, `worc`, `clm`, `longitudinal_ct`, `longitudinal_ct_test`, `lndb`, `kits21`, `kits23`, `lits`, `lidc`, `mct_ltdiag`

(`validate_config` in `uclp/config.py`.)

### `same_folder`

Requires **`image_pattern`** and **`label_pattern`**.

### Common optional keys

- `output_dir` — default `./nnUNet_raw/`.
- `random_seed` — default `42`.
- `labels_to_keep` / `labels_to_remove` — see README.
- `simple_mode: true` — no VOI cropping/augmentation; most shipped `configs/` use this.
- Adapter-specific keys — copy from the nearest example YAML and `ADAPTERS.md`.

**Deprecated:** `offset_range_mm` is ignored (README).

---

## Procedure

1. Clarify structure (formats, separate vs co-located labels, phases/raters).
2. Map structure → adapter (`ADAPTERS.md`, [configs/README](configs/README.md#adapter-selection-guide), registry above).
3. Clone the closest YAML from [Example configs](#example-configs-in-this-repo).
4. Pick an `id` that does not collide with existing datasets in the target `output_dir` (search other configs or ask the user).
5. Fill paths; run the command.

---

## Example configs in this repo

Use as templates (replace local paths with the user’s):

| Topic | Path | Adapter |
|-------|------|---------|
| MSD Decathlon | `configs/MSD/msd_liver.yaml` | `msd` |
| WORC multi-rater / single-lesion | `configs/WORC/worc_crlm.yaml`, `worc_gist.yaml` | `worc` |
| WAW-TACE | `configs/WAW/waw_tace.yaml` | `waw_tace` |
| KiTS23 | `configs/KiTS23/kits23.yaml` | `kits23` |
| LIDC-IDRI | `configs/LIDC/lidc.yaml` | `lidc` |
| LiTS | `configs/LiTS/lits.yaml` | `lits` |
| Longitudinal CT | `configs/Longitudinal-CT/longitudinal_ct.yaml` | `longitudinal_ct` |
| CLM | `configs/CLM/clm.yaml` | `clm` |
| CECT | `configs/CECT/cect.yaml` | `cect` |
| LNDb | `configs/LNDb/lndb.yaml` | `lndb` |
| MSWAL | `configs/MSWAL/mswal.yaml` | `mswal` |
| MCT-LTDiag | `configs/MCT-LTDiag/mct_ltdiag.yaml` | `mct_ltdiag` |
| RUMC (nnU-Net-style trees) | `configs/RUMC/rumc_pancreas.yaml`, `rumc_bone.yaml` | `default` |

Prefer `configs/<ShortAcronym>/<dataset_key>.yaml`. Other adapters (e.g. `uls23`, `uls_challenge`) have no shipped YAML here; infer keys from `ADAPTERS.md` / adapter docstrings and `config.py`.

---

## Agent output format

1. **Config path** — e.g. `configs/MyDataset/mydataset.yaml`.
2. **One** fenced `bash` block, concrete path (no `<CONFIG_PATH>` unless the user asked for a template only):

```bash
python -m uclp.uclp_preprocess --config configs/MyDataset/mydataset.yaml
```

3. **Assumptions** — adapter, `simple_mode`, label filtering, absolute vs relative paths (and cwd).
4. **Preflight** — `pip install -r requirements.txt`; paths in YAML exist; `id` chosen to avoid collisions in `output_dir`.

---

## When to stop and escalate

- **No registered adapter fits** — add a function in `uclp/io_utils.py` and register it in `get_adapter()`; see [ADAPTERS.md — Creating Custom Adapters](ADAPTERS.md#creating-custom-adapters). Do not force `default`/`msd` on a mismatched tree.
- **Validation errors** — align YAML with `uclp/config.py` (missing fields, paths, `Unknown adapter`).

---

## Note

This file is instruction-only. Binarization and traceability of outputs are described in [README.md](README.md) (“Output Format”).
