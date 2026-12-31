# Data

## Source

| | |
|---|---|
| Name | Steel Plates Faults |
| Repository | UCI Machine Learning Repository, https://archive.ics.uci.edu/dataset/198/steel+plates+faults |
| DOI | 10.24432/C5J88N |
| Donor | Semeion, Research Center of Sciences of Communication, Via Sersale 117, Rome, Italy |
| Donated | October 25, 2010 |
| License | Creative Commons Attribution 4.0 International (CC BY 4.0) |

The CC BY 4.0 license allows the data to be shared and adapted as long as the source is credited,
so the original files may be stored in this repository.

## Folder contents

| File | Description |
|---|---|
| `raw/Faults.NNA` | Original data: 1,941 rows × 34 columns, space/tab separated, no header. **Never modified.** |
| `raw/Faults27x7_var` | The 34 column names, one per line (27 features + 7 one-hot defect columns) |
| `processed/train.csv` | 1,552 rows (80%), created once by `data.make_split()` in notebook 01 |
| `processed/test.csv` | 389 rows (20%), opened only by Member 6 in notebook 05b |

The `processed/` files contain the 27 original features, `target` (integer 0–6), and `target_name`.
The split is stratified on the target with `random_state=42`.

## Data characteristics

- The data are features extracted from surface inspection images, **not images**.
- One row = one defect region, not one plate.
- Seven defect types: Pastry (158), Z_Scratch (190), K_Scatch (391), Stains (72), Dirtiness (55),
  Bumps (402), Other_Faults (673). The spelling `K_Scatch` follows the original dataset.
- No missing values and no duplicates. Every row has exactly one label.
- `TypeOfSteel_A400` = 1 − `TypeOfSteel_A300`, so A400 is dropped from all scenarios.

Each variable is described in `docs/variable_dictionary.md`.

## Citation (IEEE)

Dataset:

> M. Buscema, S. Terzi, and W. Tastle, "Steel Plates Faults," UCI Machine Learning Repository, 2010,
> doi: 10.24432/C5J88N.

Original paper:

> M. Buscema, S. Terzi, and W. Tastle, "A new meta-classifier," in *Proc. Annu. Meeting North American
> Fuzzy Information Processing Society (NAFIPS)*, 2010, doi: 10.1109/NAFIPS.2010.5548298.
