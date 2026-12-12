# Smart Parking: Deteksi dan Penghitungan Slot Parkir Terisi dan Kosong dengan YOLOv8n-Seg

Project akhir mata kuliah **Pengolahan Citra Digital**, Program Studi Sistem Informasi, Fakultas Teknik, Universitas Trunojoyo Madura (2026).

Model mendeteksi setiap slot parkir pada foto lahan parkir terbuka sebagai poligon (segmentasi instans) lalu mengklasifikasikannya menjadi `space-occupied` atau `space-vacant`. Dashboard Streamlit menampilkan topeng berwarna serta jumlah dan persentase slot terisi, kosong, dan ragu. Proyek ini juga membandingkan YOLOv8n-Seg dengan baseline pengolahan citra klasik (grayscale, CLAHE, Gaussian blur, Canny, regresi logistik) dan menganalisis kegagalan model.

**Dosen pengampu:** Fitri Damayanti, S.Kom., M.Kom.

| Nama | NIM |
|---|---|
| Khofifah | 240441100004 |
| Elfina Lukna Zunaida | 240441100013 |
| Nayzila Sukma Laudyandana | 240441100037 |

## Isi repositori

```
.
├── app.py                         # dashboard Streamlit
├── models/best.pt                 # bobot YOLOv8n-Seg hasil pelatihan (imgsz 1280)
├── Project_Akhir_PCD_v3.ipynb     # notebook pelatihan, evaluasi, dan pembuatan app.py
├── figures/                       # gambar dan tabel hasil (tahapan PCD, kurva training,
│                                  #   confusion matrix, analisis kegagalan, kalibrasi ambang)
├── demo/                          # gambar hasil deteksi cadangan untuk presentasi
├── requirements.txt
└── README.md
```

## Dataset

- **Nama:** Open Space Parking Occupancy Dataset (bermalA, 2025)
- **Sumber:** https://github.com/bermalA/open-space-parking-dataset
- **Isi:** 731 gambar 1280×640 piksel (train 518, valid 144, test 69), 2 kelas, label poligon format YOLO segmentation.
- Lisensi dataset mengikuti berkas `LICENSE` pada repositori sumber.
- Dataset **tidak disertakan** di repositori ini. Unduh dari tautan di atas.

## Menjalankan dashboard (demo)

Membutuhkan Python 3.10 atau lebih baru.

```bash
pip install -r requirements.txt
MODEL_PATH=models/best.pt streamlit run app.py
```

Windows PowerShell:

```powershell
pip install -r requirements.txt
$env:MODEL_PATH="models/best.pt"; streamlit run app.py
```

Buka alamat yang tampil di terminal (biasanya http://localhost:8501), unggah foto parkiran, lalu tekan **Mulai Deteksi**.

Pengaturan di sidebar:

| Pengaturan | Nilai awal | Keterangan |
|---|---|---|
| Confidence minimum deteksi | 0,25 | Deteksi di bawah nilai ini diabaikan |
| Confidence untuk dihitung TERISI | 0,50 (atau isi `CONF_TERISI`) | Slot terisi dengan skor di bawah nilai ini ditandai RAGU (kuning) dan tidak dihitung terisi |
| imgsz | 1280 | Model dilatih pada 1280. Turunkan ke 960 bila terlalu lambat |
| IoU NMS | 0,6 | Makin kecil, makin agresif menghapus deteksi tumpang tindih |

Variabel lingkungan:

- `MODEL_PATH`: lokasi bobot model (bawaan `best.pt`).
- `CONF_TERISI`: ambang awal RAGU. Hasil kalibrasi pada data valid adalah **0,25**, misalnya `CONF_TERISI=0.25 streamlit run app.py`.

Bila demo langsung gagal, gambar hasil cadangan ada di folder `demo/`.

## Menjalankan notebook (pelatihan dan evaluasi)

Notebook disusun untuk **Google Colab dengan GPU T4**.

1. Unggah `open-space-parking-dataset-main.zip` ke `MyDrive/Smart_Parking/dataset/`.
2. Buka `Project_Akhir_PCD_v3.ipynb` di Colab, aktifkan GPU (Runtime > Change runtime type > T4 GPU).
3. Jalankan sel dari atas ke bawah. Pelatihan 100 epoch pada imgsz 1280 memakan sekitar 3,5 jam.
4. Sel bagian 10 menulis `app.py` dan menjalankan dashboard lewat URL proxy Colab. URL ini mati saat sesi berakhir.

Ringkasan isi notebook: validasi dan pembersihan label (bagian 4), kemiripan data train dan test (5b), tahapan pengolahan citra (5c), baseline klasik (5d), pelatihan (6), evaluasi test (7), pencocokan per slot, galat jumlah, dan kalibrasi ambang (7b sampai 7g), prediksi (8), dashboard (10), serta pembuatan folder repositori dan demo cadangan (10b dan 10c).

## Hasil ringkas (data test, 69 gambar, 5.236 slot)

| Ukuran | Nilai |
|---|---|
| Mask mAP50 / mAP50-95 | 0,986 / 0,683 |
| Box mAP50 / mAP50-95 | 0,990 / 0,820 |
| Waktu inferensi (Tesla T4) | sekitar 15 ms per gambar |
| Akurasi kelas pada slot tercocokkan (YOLOv8n-Seg) | 100% (5.215 dari 5.215) |
| Akurasi baseline: regresi logistik / ambang tepi | 94,54% / 77,88% |
| Deteksi berlebih / terlewat / salah kelas | 153 / 21 / 0 |
| Galat rata-rata jumlah slot per gambar (MAE) | 1,91 |

Kesalahan model berupa deteksi berlebih dan slot kecil yang terlewat, bukan salah kelas. Analisis lengkap ada pada laporan.

## Keterbatasan

- Gambar test sangat mirip dengan gambar train (rasio jarak median 0,99, lihat bagian 5b notebook), sehingga angka di atas belum menggambarkan performa pada lahan parkir baru.
- Baseline klasik diberi posisi slot dari label, sedangkan YOLO harus menemukan slot sendiri, jadi perbandingannya belum sepenuhnya setara.
- Slot yang tidak dilabeli pada foto akan terhitung sebagai deteksi berlebih walaupun model benar.
- Kelas vacant hanya sekitar 26 persen data, dan kinerja mask-nya sedikit di bawah occupied.

## Referensi utama

- Jocher, G., Chaurasia, A., & Qiu, J. (2023). Ultralytics YOLOv8. https://github.com/ultralytics/ultralytics
- Almeida, P. R. L., dkk. (2015). PKLot: A robust dataset for parking lot classification. *Expert Systems with Applications*, 42(11).
- bermalA. (2025). Open-Space Parking Occupancy Dataset. https://github.com/bermalA/open-space-parking-dataset

Daftar pustaka lengkap ada pada laporan akhir.
