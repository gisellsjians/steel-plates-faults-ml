# Kamus Variabel — Steel Plates Faults

Dataset UCI *Steel Plates Faults*: 1.941 baris, 27 variabel fitur, 7 kelas cacat (target ditangani terpisah). Variabel dibagi menjadi 14 data mentah (posisi, ukuran, luminositas, konteks produksi) dan 13 variabel turunan.

**Notasi:** ΔX = X_Maximum − X_Minimum; ΔY = Y_Maximum − Y_Minimum; L = Length_of_Conveyer.

**Status:**
- *Data mentah*: hasil pengukuran asli, tidak ada rumus.
- *Terverifikasi*: rumus dicocokkan ke seluruh 1.941 baris di `notebooks/01_data_preparation.ipynb` dan lolos dengan selisih maksimum ≤ 1×10⁻⁴ (selisih sisa ≈ 5,5×10⁻⁵ adalah efek pembulatan 4 desimal pada data asli).
- *Interpretasi*: rumus persisnya tidak dapat dipastikan; penjelasan berdasarkan perilaku data.

| Variabel | Kelompok | Penjelasan | Rumus | Status | Satuan |
|---|---|---|---|---|---|
| `X_Minimum` | Posisi cacat | Koordinat X terkecil area cacat pada pelat (tepi kiri kotak pembatas). | - | Data mentah | piksel* |
| `X_Maximum` | Posisi cacat | Koordinat X terbesar area cacat (tepi kanan kotak pembatas). | - | Data mentah | piksel* |
| `Y_Minimum` | Posisi cacat | Koordinat Y terkecil area cacat (tepi bawah kotak pembatas). | - | Data mentah | piksel* |
| `Y_Maximum` | Posisi cacat | Koordinat Y terbesar area cacat (tepi atas kotak pembatas). | - | Data mentah | piksel* |
| `Pixels_Areas` | Ukuran cacat | Luas area cacat, dihitung dari jumlah piksel. | - | Data mentah | piksel |
| `X_Perimeter` | Ukuran cacat | Ukuran keliling cacat pada arah X. | - | Data mentah | piksel* |
| `Y_Perimeter` | Ukuran cacat | Ukuran keliling cacat pada arah Y. | - | Data mentah | piksel* |
| `Sum_of_Luminosity` | Luminositas | Jumlah nilai luminositas seluruh piksel dalam area cacat. | - | Data mentah | tingkat keabuan × piksel* |
| `Minimum_of_Luminosity` | Luminositas | Nilai luminositas terendah di dalam area cacat. | - | Data mentah | tingkat keabuan (0–255)* |
| `Maximum_of_Luminosity` | Luminositas | Nilai luminositas tertinggi di dalam area cacat. | - | Data mentah | tingkat keabuan (0–255)* |
| `Length_of_Conveyer` | Konteks produksi | Panjang konveyor yang tercatat untuk pelat tersebut; dipakai sebagai pembagi pada Edges_Index dan Outside_X_Index. | - | Data mentah | tidak diketahui |
| `TypeOfSteel_A300` | Konteks produksi | Indikator biner jenis baja A300 (1 = A300). | - | Data mentah | biner |
| `TypeOfSteel_A400` | Konteks produksi | Indikator biner jenis baja A400 (1 = A400). | `TypeOfSteel_A400 = 1 − TypeOfSteel_A300` | Terverifikasi (identitas) | biner |
| `Steel_Plate_Thickness` | Konteks produksi | Tebal pelat baja. | - | Data mentah | tidak diketahui |
| `Edges_Index` | Turunan | Kedekatan cacat dengan tepi pelat arah X, dinormalkan terhadap panjang konveyor (0 = tepat di tepi, 1 = tepat di tengah). | `2·min(X_Minimum, L − X_Maximum) / L` | Terverifikasi | tanpa satuan |
| `Empty_Index` | Turunan | Bagian kotak pembatas yang tidak terisi piksel cacat. | `1 − Pixels_Areas / (ΔX·ΔY)` | Terverifikasi | tanpa satuan |
| `Square_Index` | Turunan | Seberapa mendekati persegi kotak pembatas (1 = persegi). | `min(ΔX, ΔY) / max(ΔX, ΔY)` | Terverifikasi | tanpa satuan |
| `Outside_X_Index` | Turunan | Proporsi lebar pelat (arah X) yang dilintasi cacat. | `ΔX / L` | Terverifikasi | tanpa satuan |
| `Edges_X_Index` | Turunan | Rasio lebar kotak pembatas terhadap keliling X. | `ΔX / X_Perimeter` | Terverifikasi | tanpa satuan |
| `Edges_Y_Index` | Turunan | Rasio panjang kotak pembatas terhadap keliling Y. | `ΔY / Y_Perimeter` | Terverifikasi | tanpa satuan |
| `Outside_Global_Index` | Turunan | Penanda arah dominan kotak pembatas: 1 jika lebih panjang di Y, 0 jika lebih lebar di X, 0,5 jika sama. | `1 jika ΔY > ΔX; 0 jika ΔX > ΔY; 0,5 jika sama` | Terverifikasi | tanpa satuan |
| `LogOfAreas` | Turunan | Logaritma luas cacat. | `log10(Pixels_Areas)` | Terverifikasi | log10(piksel) |
| `Log_X_Index` | Turunan | Logaritma lebar kotak pembatas. | `log10(ΔX)` | Terverifikasi | log10(piksel)* |
| `Log_Y_Index` | Turunan | Logaritma panjang kotak pembatas. | `log10(ΔY)` | Terverifikasi | log10(piksel)* |
| `Orientation_Index` | Turunan | Orientasi cacat: positif jika memanjang ke Y, negatif jika ke X, 0 jika persegi. | `(ΔY − ΔX) / max(ΔX, ΔY)` | Terverifikasi | tanpa satuan |
| `Luminosity_Index` | Turunan | Selisih rata-rata luminositas cacat terhadap nilai tengah 128, dinormalkan. | `(Sum_of_Luminosity / Pixels_Areas − 128) / 128` | Terverifikasi | tanpa satuan |
| `SigmoidOfAreas` | Turunan | Fungsi sigmoid dari luas cacat; nilai jenuh mendekati 1 untuk cacat besar. | `tidak diketahui (sigmoid dari luas)` | Interpretasi | tanpa satuan |

\* Satuan **diasumsikan**: dokumentasi UCI tidak mencantumkan satuan. Koordinat dan keliling hampir pasti dalam piksel citra, dan luminositas dalam skala keabuan 8-bit (nilai maksimum 253 dan konstanta 128 pada Luminosity_Index). `Length_of_Conveyer` dan `Steel_Plate_Thickness` sengaja ditulis *tidak diketahui*.

## Catatan per variabel

| Variabel | Catatan |
|---|---|
| `X_Minimum` | Rentang 0–1.705. |
| `X_Maximum` | Selalu ≤ Length_of_Conveyer (diuji, 0 pelanggaran). ΔX = X_Maximum − X_Minimum. |
| `Y_Minimum` | Rentang 6.712–12.987.660. |
| `Y_Maximum` | ΔY = Y_Maximum − Y_Minimum. |
| `Pixels_Areas` | Rentang 2–152.655; sangat menceng ke kanan. |
| `X_Perimeter` | Skewness sangat tinggi. |
| `Y_Perimeter` | Skewness tertinggi di dataset. |
| `Sum_of_Luminosity` | Sum_of_Luminosity / Pixels_Areas = rata-rata luminositas per piksel (dipakai di Luminosity_Index). |
| `Minimum_of_Luminosity` | Rentang 0–203. |
| `Maximum_of_Luminosity` | Rentang 37–253. |
| `Length_of_Conveyer` | 84 nilai unik (1.227–1.794). Dengan Steel_Plate_Thickness dan jenis baja, membawa konteks lini produksi. |
| `TypeOfSteel_A300` | TypeOfSteel_A300 + TypeOfSteel_A400 = 1 pada 1.941 baris (terverifikasi). |
| `TypeOfSteel_A400` | Redundan sempurna (r = −1), dibuang di config.DROP_FEATURES. |
| `Steel_Plate_Thickness` | 24 nilai unik (40–300). Satuan tidak dinyatakan pada dokumentasi data, jadi tidak ditebak. |
| `Edges_Index` | L = Length_of_Conveyer. Selisih maks 5,5×10⁻⁵ (efek pembulatan 4 desimal). |
| `Empty_Index` | Selisih maks 5,5×10⁻⁵. |
| `Square_Index` | Selisih maks 5,5×10⁻⁵. |
| `Outside_X_Index` | Selisih maks 5,5×10⁻⁵. |
| `Edges_X_Index` | Selisih maks 5,5×10⁻⁵. |
| `Edges_Y_Index` | Selisih maks 5,5×10⁻⁵. |
| `Outside_Global_Index` | Hanya 3 nilai unik; selisih maks 0 (cocok persis). Nama indeks tidak berarti proporsi di luar pelat. |
| `LogOfAreas` | Selisih maks 5,5×10⁻⁵. |
| `Log_X_Index` | Selisih maks 5,4×10⁻⁵. |
| `Log_Y_Index` | Selisih maks 5,4×10⁻⁵. |
| `Orientation_Index` | Selisih maks 5,5×10⁻⁵. |
| `Luminosity_Index` | Selisih maks 5,5×10⁻⁵. Angka 128 menunjukkan skala keabuan 8-bit. |
| `SigmoidOfAreas` | Rentang 0,119–1,0; r = 0,878 dengan LogOfAreas, Spearman terhadap luas 0,98. Bukan fungsi luas semata: S ≥ 0,9999 mulai pada luas 543, tetapi masih ada S < 0,9999 pada luas hingga 1.170, jadi ada variabel lain di rumusnya. |

## Ringkasan

- 14 variabel mentah + 13 turunan = 27 variabel.
- 12 rumus turunan terverifikasi; `SigmoidOfAreas` berstatus interpretasi.
- `TypeOfSteel_A400` = 1 − `TypeOfSteel_A300` (identitas terverifikasi), jadi hanya 26 fitur efektif yang masuk pemodelan (skenario A).
- Fitur konteks produksi (`Length_of_Conveyer`, `TypeOfSteel_*`, `Steel_Plate_Thickness`) membawa informasi lini produksi, bukan bentuk cacat; lihat `02_eda.ipynb` bagian 6.

Sumber verifikasi: `results/tables/data_verifikasi_rumus.csv` (Anggota 1).
