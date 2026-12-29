**Imbalance.** Kelas mayoritas `Other_Faults` (34,7%, n = 538) dan minoritas `Dirtiness` (2,8%, n = 44); rasio maks/min = 12,2. Kelas kecil lain: `Stains` (3,7%), `Pastry` (8,1%), `Z_Scratch` (9,8%). Akurasi menyesatkan, jadi macro-F1 dan balanced accuracy dipakai.

**Skewness.** Paling menceng ke kanan: `Y_Perimeter` (36,1), `X_Perimeter` (22,6), `Pixels_Areas` (15,6), `Sum_of_Luminosity` (8,9), `Outside_X_Index` (4,7). 9 dari 27 fitur punya |skew| > 1. Nilai ekstrem pada ukuran dan luminositas adalah cacat besar yang sah, jadi tidak dibuang; log1p menurunkan skew sehingga relevan untuk model linear, jarak, dan margin, tetapi tidak untuk pohon.

**Korelasi |r| > 0,9** (7 pasangan): `TypeOfSteel_A300`–`TypeOfSteel_A400` (-1,000); `Y_Minimum`–`Y_Maximum` (1,000); `X_Minimum`–`X_Maximum` (0,990); `Pixels_Areas`–`Sum_of_Luminosity` (0,978); `Pixels_Areas`–`X_Perimeter` (0,969); `X_Perimeter`–`Y_Perimeter` (0,929); `X_Perimeter`–`Sum_of_Luminosity` (0,913). Alasan tiap pasangan ada di `tab02_pasangan_korelasi_tinggi.csv`.

**Profil median per kelas.** Fitur dengan jarak median antar kelas terbesar (relatif IQR): `Sum_of_Luminosity` (9,1), `Pixels_Areas` (8,7), `Outside_X_Index` (6,6), `X_Perimeter` (3,8), `Log_X_Index` (2,8). Arah per kelas dibaca dari `fig02_profil_median_kelas.png`.

**Konteks produksi.** Kelas dan jenis baja berasosiasi kuat (chi-square p = 2.9e-113, Cramér's V = 0,59). Hampir seluruhnya satu jenis baja: `Z_Scratch` 89,5% A300, `K_Scatch` 99,7% A400, `Stains` 98,3% A400, `Dirtiness` 86,4% A400. Tebal pelat dan `Length_of_Conveyer` juga berbeda antar kelas (Kruskal-Wallis p = 2e-108 dan 3e-64). Artinya sebagian daya prediksi bisa berasal dari lini produksi, bukan bentuk cacat; dicatat untuk tabel sidik jari.

**Uji pilot RF default** (StratifiedGroupKFold 5-fold (221 grup)): skenario A (26 fitur) macro-F1 0,596; skenario B (19 fitur) macro-F1 0,473; skenario C (3 fitur) macro-F1 0,397. Selisih terhadap A: B −0,123, C −0,199.

Kelas tersulit (skenario A): `Dirtiness` (F1 0,36), `Pastry` (F1 0,52), `Bumps` (F1 0,63); paling mudah: `K_Scatch` (0,90), `Stains` (0,90).