# Tugas 2 IPSD — Klasifikasi Foto Kulit Mpox
Nama / NIM: Kasih Pratama 109102500009
Nama / NIM: Ulyva Lia Ramadhani 109102500010
Nama / NIM: Azril Pratama Nugroho 09102500020
Nama / NIM: Duta Sekar Alim 109102500022
Nama / NIM: Ihsanul Rizky Merdiansyah 109102500026

## Video
https://youtu.be/YOUR_VIDEO_LINK_HERE

## Dataset
https://www.kaggle.com/datasets/joydippaul/mpox-skin-lesion-dataset-version-20-msld-v20

## Hasil (rata-rata 5 fold)
| Metrik | Dengan augmentasi | Tanpa augmentasi |
|---|---|---|
| Accuracy | 0.496 | 0.412 |
| Precision | 0.459 | 0.342 |
| Recall | 0.496 | 0.412 |
| F1-score | 0.449 | 0.319 |
| ROC-AUC | 0.765 | 0.729 |

## Gambar
![Ukuran gambar](cek_ukuran.png)
![Loss fold 1](hasil_dengan_aug/training_fold1.png)
![Confusion matrix fold 1](hasil_dengan_aug/confusion_matrix_fold1.png)

## Jawaban pertanyaan
1. **Apakah augmentasi membantu? Tunjukkan dengan angka dari tabel di atas.**  
   Ya, data augmentasi sangat membantu meningkatkan performa model SimpleCNN di semua metrik evaluasi. Akurasi rata-rata meningkat dari 0.412 (41.2%) menjadi 0.496 (49.6%), nilai F1-score melonjak dari 0.319 menjadi 0.449 (+13.0%), dan ROC-AUC naik dari 0.729 menjadi 0.765. Augmentasi memberikan variasi sudut, pencahayaan, dan rotasi yang memperkaya pola latih serta menahan model dari overfitting pada data asli yang terbatas.

2. **Lihat confusion matrix. Kelas mana yang paling sering salah ditebak, dan tertukar dengan kelas apa?**  
   Kelas yang paling sering salah ditebak adalah **HFMD (Flu Singapura)** yang tertukar menjadi **Monkeypox** sebanyak 46 sampel, disusul oleh **Chickenpox** menjadi Monkeypox (35 sampel) dan **Healthy** menjadi Monkeypox (32 sampel). Hal ini terjadi karena jumlah data latih Monkeypox mendominasi secara signifikan (~2.800 sampel per fold) sehingga model memiliki bias kuat ke kelas tersebut, ditambah lesi HFMD dan cacar air memiliki kemiripan morfologi visual berupa lepuhan/bintik merah yang sulit dibedakan oleh CNN sederhana.

3. **Berapa recall kelas Monkeypox? Mengapa recall lebih penting daripada accuracy untuk penyakit menular?**  
   Recall untuk kelas Monkeypox adalah **0.888 (88.8%)** di mana 111 dari 125 kasus Mpox pada data uji berhasil dikenali. Recall jauh lebih krusial dibanding akurasi umum pada penyakit menular karena *False Negative* (penderita Mpox salah didiagnosis sehat atau penyakit ringan) berakibat fatal: penderita tidak diisolasi dan akan terus menularkan virus ke masyarakat luas hingga memicu wabah. Sementara *False Positive* hanya mengakibatkan tes PCR konfirmasi lanjutan yang jauh lebih aman secara epidemiologi.

4. **Menurut kalian, mengapa model ini masih sering salah? Sebutkan satu cara untuk memperbaikinya.**  
   Model ini masih sering salah karena arsitektur SimpleCNN terlalu sederhana (hanya 2 lapisan konvolusi) tanpa *Batch Normalization*, *Dropout*, atau *Residual Connection*, sehingga kapasitas representasi fiturnya sangat terbatas untuk membedakan corak tekstur lesi kulit yang rumit. Cara paling efektif untuk memperbaikinya adalah menerapkan **Transfer Learning menggunakan arsitektur CNN modern yang sudah terlatih (seperti ResNet-18 atau EfficientNet-B0)**, dipadukan dengan **Weighted Cross-Entropy Loss** atau **Focal Loss** untuk mengatasi ketimpangan jumlah sampel antar kelas.
