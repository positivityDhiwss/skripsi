# Ablasi Lévy Flight pada BHOA untuk Seleksi Fitur NIDS

Kode skripsi S1 Ilmu Komputer UGM: studi ablasi Lévy Flight (LF) dan Local Search
(LS) pada Binary Horse Herd Optimization Algorithm, dengan UNSW-NB15 dan
CIC-IDS2017. Revisi 19 Desember 2026 mencakup tiga skenario UNSW-NB15,
Persamaan (3.5), sensitivitas seed dan pilihan H3 deskriptif.

| Varian | LF | LS |
|---|---|---|
| V0 | tidak | tidak |
| V1 | ya | tidak |
| V2 | tidak | ya |
| V3 | ya | ya |

## Menyiapkan lingkungan

Gunakan Python 3.12. Lingkungan revisi diuji dengan Python 3.12.16 dan versi
dependensi dalam `requirements.txt`. Lingkungan ini berbeda dari pilot
historis; berkas hasil pilot tidak ditimpa oleh perbaikan kode.

Clone ke folder `ablation_bhoa`. Jalankan perintah modul dari folder induknya.
Contoh berikut berlaku untuk PowerShell; perintah modul satu baris juga dapat
digunakan pada shell lain.

```powershell
git clone --branch main https://github.com/positivityDhiwss/skripsi.git ablation_bhoa
git -C ablation_bhoa rev-parse HEAD
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r ablation_bhoa/requirements.txt
python -m ablation_bhoa.sanity_check
```

Jika revisi diterima sebagai patch, terapkan pada salinan commit acuan
`570a9c96f1889792c785826a26fd806b649af7aa` sebelum menjalankan perintah di bawah.
Periksa patch terlebih dahulu dengan `git apply --check` dari direktori
repositori, lalu gunakan `git apply` pada berkas yang sama. Versi sumber aktual
dan keadaan perubahan lokal selalu dicatat dalam `run_config.json`.

Catat SHA dari perintah di atas. Untuk mengulang eksperimen pada salinan baru,
gunakan `git -C ablation_bhoa checkout --detach SHA_TERCATAT` dengan SHA
aktual sebelum instalasi. Commit `4d751d904059` pada Lampiran B adalah
acuan historis dan belum mencakup analisis tambahan ini. Cabang Git
`main` dan parameter eksperimen `--profile main` dipilih secara terpisah.

## Memilih profil

Profil wajib dipilih agar parameter pilot dan utama tidak tercampur.

| Profil | Seed | Anggaran | Mode HOA | Skala LF | Latih akhir | Bootstrap |
|---|---:|---:|---|---:|---:|---:|
| `main` | 30 | 1.500 | `matlab` | 0,05 | 20.000 | 10.000 |
| `pilot` | 5 | 600 | `text` | 1,0 | 5.000 | 10.000 |
| `quick` | 2 | 300 | `matlab` | 0,05 | 5.000 | 2.000 |
| `custom` | dapat diatur | dapat diatur | dapat diatur | dapat diatur | dapat diatur | dapat diatur |

Nilai bersama: populasi 20, data pencarian 2.000, rasio validasi 0,30, 5-NN,
alpha 0,99, empat thread, dan satu kandidat LS per putaran. Nilai profil
`main`, `pilot`, dan `quick` dikunci; gunakan `custom` untuk uji di luar protokol.
`--quick` tetap tersedia sebagai alias `--profile quick`. Profil utama menggunakan seed 1000–1029. Profil utama dengan dua dataset menghasilkan 240 pencarian.

Profil `pilot` merekonstruksi parameter historis, termasuk menonaktifkan
deduplikasi dev UNSW. Profil ini tidak menjamin keluaran bit-identik dengan
eksekusi November karena versi sumber dan lingkungan historis belum tercatat
lengkap. `quick` bukan reproduksi pilot lima seed.

## Menyiapkan CIC-IDS2017 utama

Sediakan tepat delapan CSV mentah MachineLearningCVE dalam satu folder dan
CSV pilot yang benar-benar digunakan. Letakkan keluaran di luar folder mentah.

```powershell
python -m ablation_bhoa.build_cicids_disjoint `
    --raw-dir "C:\path\ke\MachineLearningCVE" `
    --pilot-csv "CICIDS2017_clean_5pct.csv" `
    --out-dev "CICIDS2017_main_dev.csv" `
    --out-test "CICIDS2017_main_test.csv"
```

Builder melakukan langkah berikut.

1. Menyamakan kolom, label biner, dan representasi numerik; inf menjadi NaN.
   NaN dipertahankan untuk imputasi dari data latih. Duplikat didefinisikan
   berdasarkan fitur dan label biner setelah normalisasi.
2. Mengecualikan seluruh kelompok fitur yang ditemukan pada pilot. Hash fitur
   tidak memasukkan label, sehingga kelompok dengan konflik label tetap utuh.
3. Mengambil subsampel kelompok dengan target total 126.039 baris dari pool
   non-pilot, menggunakan seed 202601. Alokasi proporsional jumlah kelompok
   dilakukan pada strata normal, serangan, dan konflik label. Kelompok utuh
   dapat membuat jumlah baris mendekati target.
4. Membagi sampel dengan SGKF sepuluh lipatan, shuffle dan seed 202601.
   Lipatan 0–2 selalu menjadi test, sedangkan 3–9 menjadi dev. Tidak ada
   pemilihan lipatan berdasarkan hasil klasifikasi. Target dev/test
   88.227/37.812 menyatakan rasio sekitar 70:30, bukan jaminan jumlah persis.
5. Memastikan tidak ada irisan hash pilot–dev, pilot–test, maupun dev–test.

Manifest bernama `CICIDS2017_main_test_manifest.json` (mengikuti nama test).
Manifest mencatat checksum masukan/keluaran, ukuran aktual, kelas, kelompok,
nilai hilang, seed, lingkungan, dan protokol pembagian. Berkas pendamping
`CICIDS2017_main_test_split_indices.csv` menyimpan indeks pool, kelompok, dan
lipatan. Profil utama menolak manifest lama atau checksum yang tidak cocok.
Jika file utama pernah dibuat dengan builder lama, buat kembali dengan
protokol ini dan nama keluaran baru.

## Menjalankan eksperimen

Simpan dua CSV UNSW dan CSV CIC pada folder induk atau berikan path masing-masing.
Direktori keluaran harus baru; hasil yang sudah ada tidak ditimpa.

```powershell
# Uji cepat
python -m ablation_bhoa.run_pilot --profile quick --dataset both --out results/quick_01

# Parameter pilot historis
python -m ablation_bhoa.run_pilot --profile pilot --dataset both --out results/pilot_config_01

# Eksperimen utama
python -m ablation_bhoa.run_pilot --profile main --dataset both `
    --cicids CICIDS2017_main_dev.csv `
    --cicids-test CICIDS2017_main_test.csv `
    --cicids-manifest CICIDS2017_main_test_manifest.json `
    --out results/main_01
```

Profil utama menolak data pengembangan yang tidak cukup untuk pencarian
2.000 baris dan latih akhir 20.000 baris. Jumlah search-train/validation dapat
mendekati 1.400/600 karena kelompok fitur dipertahankan. Ukuran aktual dicatat.

## Tiga evaluasi UNSW-NB15

Jalankan dari folder induk paket, dengan dua CSV UNSW di folder tersebut.

```powershell
python -m ablation_bhoa.run_pilot --profile main --dataset unsw --out results/unsw_main_01
```

Program menjalankan 120 pencarian pada UNSW (4 varian × 30 seed). Setiap
mask terpilih dievaluasi pada ketiga set di bawah, begitu juga pembanding
semua fitur. Sampel latih akhir, prapemrosesan dan mask sama di ketiga
evaluasi. Setiap pemanggilan mengukur ulang pelatihan dan prediksi.
Hasil uji tidak masuk ke fungsi fitness. Tidak ada pencarian tambahan.

| Set uji | Aturan | Baris pada CSV proposal |
|---|---|---:|
| `test` | Berkas uji lengkap | 82.332 |
| `test_dedup` | Hapus duplikat internal berdasarkan fitur dan label biner | 48.353 |
| `test_no_overlap` | Hapus baris yang seluruh vektor fiturnya ada di data pengembangan | 61.481 |

Kedua set sensitivitas dibentuk langsung dari berkas uji lengkap. Program
membandingkan semua fitur asli (34 pada versi proposal) setelah normalisasi
numerik dan penghapusan `id`, `attack_cat` dan target dari kunci. Perbandingan
dilakukan sebelum seleksi fitur, pengodean dan penskalaan. Referensinya
seluruh data pengembangan, termasuk baris yang tidak terpilih dalam 20.000
sampel latih akhir. Konflik label tidak membatalkan kecocokan fitur.
Duplikat di antara baris yang lolos tetap dipertahankan. Irisan nol untuk
vektor lengkap tidak menjamin irisan nol setelah proyeksi ke fitur terpilih.

Pada berkas proposal, 20.851 baris uji dikeluarkan dari set ketiga.
Tersisa 32.601 baris normal dan 28.880 serangan. Angka ini dihitung dari
data saat eksekusi. Proses berhenti sebelum pencarian jika satu set uji
tidak memiliki kedua kelas. Pada profil utama, 82.984 duplikat internal
dihapus dari data pengembangan sehingga tersisa 92.357 baris. Profil pilot
mempertahankan data pengembangan mentah seperti pada uji awal.

Di folder `UNSW-NB15`, keluaran tanpa akhiran berasal dari uji lengkap.
Keluaran sensitivitas menggunakan akhiran `_test_dedup` dan `_test_no_overlap`.
Untuk set ketiga, periksa berkas berikut.

- `baseline_test_no_overlap.csv` memuat pembanding semua fitur.
- `runs_test_no_overlap.csv` memuat metrik, matriks konfusi dan waktu per
  pasangan varian dan seed. Berkas sementara memakai akhiran `.partial.csv`.
- `summary_variants_test_no_overlap.csv` dan `contrasts_test_no_overlap.csv`
  memuat ringkasan serta kontras eksploratif. Fitness, jumlah fitur dan waktu
  pencarian berasal dari pencarian yang sama sehingga tidak boleh dihitung
  lagi sebagai observasi independen.

Di `run_config.json`, lihat `actual_sizes` dan `dataset_info`. Audit
`feature_overlap_dev_test` membandingkan seluruh dev dengan uji utuh,
`feature_overlap_final_train_test` membandingkan subsampel latih akhir
dengan uji utuh dan `feature_overlap_dev_test_no_overlap` memverifikasi
irisan nol. `test_no_overlap` menyimpan jumlah baris yang dikeluarkan,
komposisi kelas dan SHA-256 indeks baris yang lolos (indeks berbasis nol
berurutan sesuai berkas asal, integer 64-bit little-endian).

## Konsistensi UNSW dan sensitivitas seed

Setelah tiga evaluasi, `scenario_analysis.py` memadankan setiap baris menurut
seed dan varian. Setiap skenario harus memuat keempat varian pada setiap seed
yang diminta (120 baris untuk profil utama). Dataset, mask dan fitness wajib
identik untuk satu pencarian. Saat membaca ulang CSV gunakan
`pd.read_csv(path, dtype={"mask": str}, float_precision="round_trip")`
agar nol di depan mask dan presisi skor terjaga.

- `scenario_validation.json` mencatat seed, jumlah baris dan pemeriksaan pasangan.
- `scenario_consistency.csv` memuat dua baris. Untuk LS nonaktif gunakan V1−V0,
  untuk LS aktif V3−V2. Hitung 100 kali rerata selisih Macro-F1 berpasangan
  dalam poin persentase, beserta minimum dan maksimum ketiga efek. Persamaan
  (3.5) memakai 30 blok. Profil lain memakai jumlah bloknya sendiri.
  Sebelum pembulatan, tiga tanda searah memberi `consistent_positive` atau
  `consistent_negative`. Dua tanda berlawanan memberi `reversal`. Tiga nol
  memberi `all_zero`. Nol bersama satu arah memberi `partial_positive` atau
  `partial_negative`. Arah saja tidak menjamin signifikansi atau manfaat praktis.
- `scenario_rankings.csv` mengurutkan rerata Macro-F1 skala 0–1 per skenario.
  Peringkat 1 adalah yang tertinggi. Nilai sama berbagi peringkat, misalnya
  1, 2, 2, 4. Pembanding seluruh fitur tetap terpisah.
- `seed_sensitivity.csv` dibuat per dataset hanya untuk profil utama. Bandingkan
  rerata Delta0, Delta1 dan I pada Y = −fitness untuk 1000–1029 dengan
  1005–1029. Laporkan tanda dan selisih rerata 25 dikurangi 30. Kelompok
  bersarang ini deskriptif, tanpa pencarian baru atau perubahan keputusan H1–H3.

## Statistik dan pelaporan waktu

Wilcoxon menggunakan distribusi tanda kondisional atas midrank nonnol melalui
pemrograman dinamis. Contoh `[1, -7, -6, 7, -2]` menghasilkan nilai-p 0,6875.
Jika semua selisih nol, ukuran efek rank-biserial tidak terdefinisi dan diberi
status `undefined_all_zero`; nilai-p tetap 1.

Wilcoxon adalah pilihan awal untuk efek sederhana. Uji tanda dapat dipilih
dengan `--primary-test sign --primary-test-reason "alasan metodologis"`.
Metode dan alasan harus ditetapkan sebelum melihat nilai-p; kode tidak memilih
uji berdasarkan signifikansi atau uji pendahuluan otomatis. Pilihan baku H3 adalah `--interaction-test sign_flip`.
Jika invariansi pembalikan tanda atau independensi blok tidak dapat dibenarkan,
tambahkan opsi berikut pada perintah eksperimen sebelum melihat hasil.

```powershell
--interaction-test descriptive --interaction-test-reason "Invariansi tanda tidak dapat dibenarkan"
```

Gunakan alasan metodologis aktual. Opsi berlaku untuk seluruh metrik dan
skenario pada pemanggilan tersebut. Jika keputusan berbeda antar-dataset,
jalankan per dataset dengan folder keluaran terpisah. Mode deskriptif tetap
melaporkan rerata dan interval bootstrap interaksi tetapi melewati uji H3.
Holm memakai (p1, p2, 1) dan hanya dua hasil pertama dilaporkan. Kolom
`p_primary` dan `p_holm` untuk interaksi kosong, `test_status=not_tested`.
Keputusan dan alasan tercatat di `run_config.json` serta tabel kontras.

Bootstrap utama memakai 10.000 replikasi dan seed 2026, diinisialisasi ulang
per kontras. Sign-flip eksak dipakai untuk n ≤ 16; pada 30 seed digunakan
100.000 pengacakan, seed 54321, dan koreksi tambah-satu. Holm mengoreksi tiga
kontras per metrik/dataset; hanya fitness pada laporan utama yang konfirmatori.
Analisis menolak blok hilang, duplikat, dataset campuran, dan nilai tidak finite.

Evaluasi akhir selalu melakukan fit/predict baru, termasuk untuk mask yang
berulang. Cache fitness pencarian tetap aktif dan setiap cache hit tetap
menghabiskan satu permintaan anggaran. `search_wall_s` dan waktu evaluasi
akhir merupakan pengukuran terpisah.

## Keluaran dan pemulihan catatan

`run_config.json` ditulis sebelum pencarian, berisi parameter, daftar seed,
metode statistik, versi dependensi, commit/hash sumber, identitas data, dan
ukuran aktual. Status `complete` baru ditulis setelah seluruh keluaran selesai.
Setiap percobaan menyimpan `runs.partial.csv` serta jejak dan diagnostik dalam
`checkpoints/`. Bila proses terputus, catatan yang selesai tetap tersedia;
status `running` tidak boleh dianggap sebagai eksperimen lengkap. Pemulihan
otomatis untuk melanjutkan proses belum diimplementasikan.

## Pengujian revisi

Dari direktori repositori:

```powershell
python -m unittest discover -s tests -v
```

Tes memeriksa distribusi statistik terhadap enumerasi independen, pengaman
masukan, pembagian kelompok dan manifest, audit UNSW, waktu evaluasi baru,
profil eksekusi, serta penyimpanan hasil ketika proses terputus. Fixture memakai
data sintetis. Keberhasilan tes tidak menggantikan pemeriksaan dataset asli
atau pelaksanaan 240 pencarian utama.

## Definisi operasional BHOA

Nama internal `matlab` dipertahankan sebagai alias adaptasi operasional utama.
Kecepatan mentah dipakai untuk langkah posisi, sedangkan versi yang disimpan
untuk roam berikutnya dipotong ke ±4. Posisi setelah gangguan LF juga dipotong
ke ±4. Anggota pengganti dari LS menerima kecepatan nol. Peluruhan dievaluasi
pada awal putaran dari proporsi anggaran yang telah digunakan. Revisi ini
memperjelas aturan tersebut tanpa mengubah gerak dasar optimizer.
