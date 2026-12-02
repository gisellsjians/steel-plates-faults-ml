# Data

## Sumber

| | |
|---|---|
| Nama | Steel Plates Faults |
| Repositori | UCI Machine Learning Repository, https://archive.ics.uci.edu/dataset/198/steel+plates+faults |
| DOI | 10.24432/C5J88N |
| Penyedia | Semeion, Research Center of Sciences of Communication, Via Sersale 117, Roma, Italia |
| Didonasikan | 25 Oktober 2010 |
| Lisensi | Creative Commons Attribution 4.0 International (CC BY 4.0) |

Lisensi CC BY 4.0 mengizinkan data dibagikan ulang dan dimodifikasi selama sumbernya dicantumkan,
sehingga file asli boleh disimpan di repo ini.

## Isi folder

| File | Keterangan |
|---|---|
| `raw/Faults.NNA` | Data asli: 1.941 baris × 34 kolom, dipisah spasi/tab, tanpa header. **Tidak pernah diubah.** |
| `raw/Faults27x7_var` | 34 nama kolom, satu per baris (27 fitur + 7 kolom one-hot jenis cacat) |
| `processed/train.csv` | 1.552 baris (80%), dibuat sekali oleh `data.make_split()` di notebook 01 |
| `processed/test.csv` | 389 baris (20%), hanya dibuka Anggota 6 di notebook 05b |

File `processed/` berisi 27 fitur asli, `target` (integer 0–6), dan `target_name`. Split dibuat
stratified pada target dengan `random_state=42`.

## Karakteristik data

- Data berupa fitur hasil ekstraksi citra inspeksi permukaan, **bukan gambar**.
- Satu baris = satu region cacat, bukan satu pelat.
- Tujuh jenis cacat: Pastry (158), Z_Scratch (190), K_Scatch (391), Stains (72), Dirtiness (55),
  Bumps (402), Other_Faults (673). Ejaan `K_Scatch` mengikuti dataset asli.
- Tidak ada missing value dan tidak ada duplikat; setiap baris tepat punya satu label.
- `TypeOfSteel_A400` = 1 − `TypeOfSteel_A300`, sehingga A400 dibuang dari semua skenario.

Penjelasan tiap variabel ada di `docs/kamus_variabel.md`.

## Sitasi (APA)

Dataset:

> Buscema, M., Terzi, S., & Tastle, W. (2010). *Steel Plates Faults* [Dataset]. UCI Machine
> Learning Repository. https://doi.org/10.24432/C5J88N

Paper asal:

> Buscema, M., Terzi, S., & Tastle, W. (2010). A new meta-classifier. In *2010 Annual Meeting of
> the North American Fuzzy Information Processing Society (NAFIPS)*. IEEE.
> https://doi.org/10.1109/NAFIPS.2010.5548298
