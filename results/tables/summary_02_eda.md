**Imbalance.** The majority class is `Other_Faults` (34.7%, n = 538) and the minority class is `Dirtiness` (2.8%, n = 44); the max/min ratio is 12.2. Other small classes: `Stains` (3.7%), `Pastry` (8.1%), `Z_Scratch` (9.8%). Accuracy is misleading here, so macro-F1 and balanced accuracy are used.

**Skewness.** Most skewed features: `Y_Perimeter` (36.1), `X_Perimeter` (22.6), `Pixels_Areas` (15.6), `Sum_of_Luminosity` (8.9), `Outside_X_Index` (4.7). 9 of 27 features have |skew| > 1. The extreme values in size and luminosity are valid large defects, so they are not removed; log1p reduces the skew, which matters for linear, distance-based, and margin-based models but not for trees.

**Correlation |r| > 0.9** (7 pairs): `TypeOfSteel_A300`–`TypeOfSteel_A400` (-1.000); `Y_Minimum`–`Y_Maximum` (1.000); `X_Minimum`–`X_Maximum` (0.990); `Pixels_Areas`–`Sum_of_Luminosity` (0.978); `Pixels_Areas`–`X_Perimeter` (0.969); `X_Perimeter`–`Y_Perimeter` (0.929); `X_Perimeter`–`Sum_of_Luminosity` (0.913). The reason for each pair is in `tab02_high_correlation_pairs.csv`.

**Median profile per class.** Features with the largest distance between class medians (relative to IQR): `Sum_of_Luminosity` (9.1), `Pixels_Areas` (8.7), `Outside_X_Index` (6.6), `X_Perimeter` (3.8), `Log_X_Index` (2.8). The direction for each class is shown in `fig02_class_median_profile.png`.

**Production context.** Class and steel type are strongly associated (chi-square p = 2.9e-113, Cramér's V = 0.59). Classes made almost entirely of one steel type: `Z_Scratch` 89.5% A300, `K_Scatch` 99.7% A400, `Stains` 98.3% A400, `Dirtiness` 86.4% A400. Plate thickness and `Length_of_Conveyer` also differ between classes (Kruskal-Wallis p = 2e-108 and 3e-64). Part of the predictive power may therefore come from the production line and not from the shape of the defect; this is noted for the fingerprint table.

**Pilot test, default RF** (StratifiedGroupKFold 5-fold (221 groups)): scenario A (26 features) macro-F1 0.596; scenario B (19 features) macro-F1 0.473; scenario C (3 features) macro-F1 0.397. Difference from A: B −0.123, C −0.199.

Hardest classes (scenario A): `Dirtiness` (F1 0.36), `Pastry` (F1 0.52), `Bumps` (F1 0.63); easiest: `K_Scatch` (0.90), `Stains` (0.90).