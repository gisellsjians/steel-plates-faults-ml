# Variable Dictionary — Steel Plates Faults

UCI dataset *Steel Plates Faults*: 1,941 rows, 27 feature variables, 7 defect classes (the target is handled separately). The variables are divided into 14 raw variables (position, size, luminosity, production context) and 13 derived variables.

**Notation:** ΔX = X_Maximum − X_Minimum; ΔY = Y_Maximum − Y_Minimum; L = Length_of_Conveyer.

**Status:**
- *Raw data*: original measurement, no formula.
- *Verified*: the formula was checked against all 1,941 rows in `notebooks/01_data_preparation.ipynb` and passed with a maximum difference ≤ 1×10⁻⁴ (the remaining difference of ≈ 5.5×10⁻⁵ comes from rounding to 4 decimals in the original data).
- *Interpretation*: the exact formula cannot be confirmed; the description is based on how the data behave.

| Variable | Group | Description | Formula | Status | Unit |
|---|---|---|---|---|---|
| `X_Minimum` | Defect position | Smallest X coordinate of the defect area on the plate (left edge of the bounding box). | - | Raw data | pixels* |
| `X_Maximum` | Defect position | Largest X coordinate of the defect area (right edge of the bounding box). | - | Raw data | pixels* |
| `Y_Minimum` | Defect position | Smallest Y coordinate of the defect area (bottom edge of the bounding box). | - | Raw data | pixels* |
| `Y_Maximum` | Defect position | Largest Y coordinate of the defect area (top edge of the bounding box). | - | Raw data | pixels* |
| `Pixels_Areas` | Defect size | Area of the defect, counted as the number of pixels. | - | Raw data | pixels |
| `X_Perimeter` | Defect size | Perimeter measure of the defect in the X direction. | - | Raw data | pixels* |
| `Y_Perimeter` | Defect size | Perimeter measure of the defect in the Y direction. | - | Raw data | pixels* |
| `Sum_of_Luminosity` | Luminosity | Sum of the luminosity values of all pixels in the defect area. | - | Raw data | gray level × pixels* |
| `Minimum_of_Luminosity` | Luminosity | Lowest luminosity value in the defect area. | - | Raw data | gray level (0–255)* |
| `Maximum_of_Luminosity` | Luminosity | Highest luminosity value in the defect area. | - | Raw data | gray level (0–255)* |
| `Length_of_Conveyer` | Production context | Conveyor length recorded for the plate; used as the divisor in Edges_Index and Outside_X_Index. | - | Raw data | unknown |
| `TypeOfSteel_A300` | Production context | Binary indicator of steel type A300 (1 = A300). | - | Raw data | binary |
| `TypeOfSteel_A400` | Production context | Binary indicator of steel type A400 (1 = A400). | `TypeOfSteel_A400 = 1 − TypeOfSteel_A300` | Verified (identity) | binary |
| `Steel_Plate_Thickness` | Production context | Thickness of the steel plate. | - | Raw data | unknown |
| `Edges_Index` | Derived | Distance from the defect to the plate edge in the X direction, normalized by the conveyor length (0 = exactly at the edge, 1 = exactly in the middle). | `2·min(X_Minimum, L − X_Maximum) / L` | Verified | unitless |
| `Empty_Index` | Derived | Share of the bounding box that is not filled by defect pixels. | `1 − Pixels_Areas / (ΔX·ΔY)` | Verified | unitless |
| `Square_Index` | Derived | How close the bounding box is to a square (1 = square). | `min(ΔX, ΔY) / max(ΔX, ΔY)` | Verified | unitless |
| `Outside_X_Index` | Derived | Proportion of the plate width (X direction) covered by the defect. | `ΔX / L` | Verified | unitless |
| `Edges_X_Index` | Derived | Ratio of the bounding box width to the X perimeter. | `ΔX / X_Perimeter` | Verified | unitless |
| `Edges_Y_Index` | Derived | Ratio of the bounding box length to the Y perimeter. | `ΔY / Y_Perimeter` | Verified | unitless |
| `Outside_Global_Index` | Derived | Marks the dominant direction of the bounding box: 1 if longer in Y, 0 if wider in X, 0.5 if equal. | `1 if ΔY > ΔX; 0 if ΔX > ΔY; 0.5 if equal` | Verified | unitless |
| `LogOfAreas` | Derived | Logarithm of the defect area. | `log10(Pixels_Areas)` | Verified | log10(pixels) |
| `Log_X_Index` | Derived | Logarithm of the bounding box width. | `log10(ΔX)` | Verified | log10(pixels)* |
| `Log_Y_Index` | Derived | Logarithm of the bounding box length. | `log10(ΔY)` | Verified | log10(pixels)* |
| `Orientation_Index` | Derived | Orientation of the defect: positive if elongated along Y, negative if along X, 0 if square. | `(ΔY − ΔX) / max(ΔX, ΔY)` | Verified | unitless |
| `Luminosity_Index` | Derived | Difference between the mean luminosity of the defect and the midpoint 128, normalized. | `(Sum_of_Luminosity / Pixels_Areas − 128) / 128` | Verified | unitless |
| `SigmoidOfAreas` | Derived | Sigmoid function of the defect area; saturates near 1 for large defects. | `unknown (sigmoid of the area)` | Interpretation | unitless |

\* The unit is **assumed**: the UCI documentation does not state units. Coordinates and perimeters are almost certainly in image pixels, and luminosity in an 8-bit gray scale (maximum value 253 and the constant 128 in Luminosity_Index). `Length_of_Conveyer` and `Steel_Plate_Thickness` are deliberately marked *unknown*.

## Notes per variable

| Variable | Note |
|---|---|
| `X_Minimum` | Range 0–1,705. |
| `X_Maximum` | Always ≤ Length_of_Conveyer (tested, 0 violations). ΔX = X_Maximum − X_Minimum. |
| `Y_Minimum` | Range 6,712–12,987,661. |
| `Y_Maximum` | ΔY = Y_Maximum − Y_Minimum. |
| `Pixels_Areas` | Range 2–152,655; strongly right-skewed. |
| `X_Perimeter` | Very high skewness. |
| `Y_Perimeter` | Highest skewness in the dataset. |
| `Sum_of_Luminosity` | Sum_of_Luminosity / Pixels_Areas = mean luminosity per pixel (used in Luminosity_Index). |
| `Minimum_of_Luminosity` | Range 0–203. |
| `Maximum_of_Luminosity` | Range 37–253. |
| `Length_of_Conveyer` | 84 unique values (1,227–1,794). Together with Steel_Plate_Thickness and steel type, it carries the production line context. |
| `TypeOfSteel_A300` | TypeOfSteel_A300 + TypeOfSteel_A400 = 1 in all 1,941 rows (verified). |
| `TypeOfSteel_A400` | Perfectly redundant (r = −1), dropped in config.DROP_FEATURES. |
| `Steel_Plate_Thickness` | 24 unique values (40–300). The data documentation does not state the unit, so it is not guessed. |
| `Edges_Index` | L = Length_of_Conveyer. Max. difference 5.5×10⁻⁵ (effect of rounding to 4 decimals). |
| `Empty_Index` | Max. difference 5.5×10⁻⁵. |
| `Square_Index` | Max. difference 5.5×10⁻⁵. |
| `Outside_X_Index` | Max. difference 5.5×10⁻⁵. |
| `Edges_X_Index` | Max. difference 5.5×10⁻⁵. |
| `Edges_Y_Index` | Max. difference 5.5×10⁻⁵. |
| `Outside_Global_Index` | Only 3 unique values; max. difference 0 (exact match). Despite its name, the index is not a proportion outside the plate. |
| `LogOfAreas` | Max. difference 5.5×10⁻⁵. |
| `Log_X_Index` | Max. difference 5.4×10⁻⁵. |
| `Log_Y_Index` | Max. difference 5.4×10⁻⁵. |
| `Orientation_Index` | Max. difference 5.5×10⁻⁵. |
| `Luminosity_Index` | Max. difference 5.5×10⁻⁵. The number 128 points to an 8-bit gray scale. |
| `SigmoidOfAreas` | Range 0.119–1.0; r = 0.878 with LogOfAreas, Spearman with area 0.98. Not a function of area alone: S ≥ 0.9999 starts at area 543, but S < 0.9999 still occurs at areas up to 1,170, so another variable is part of the formula. |

## Summary

- 14 raw variables + 13 derived variables = 27 variables.
- 12 derived formulas are verified; `SigmoidOfAreas` has the status interpretation.
- `TypeOfSteel_A400` = 1 − `TypeOfSteel_A300` (verified identity), so only 26 effective features enter the modelling (scenario A).
- The production context features (`Length_of_Conveyer`, `TypeOfSteel_*`, `Steel_Plate_Thickness`) carry information about the production line, not about the shape of the defect; see Section 6 of `02_eda.ipynb`.

Verification source: `results/tables/data_formula_verification.csv` (Member 1).
