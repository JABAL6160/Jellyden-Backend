import time
import pickle
import torch
import numpy as np
from ultralytics import YOLO

DANGER_MAP = {
    "barrel_jellyfish":                 {"level": "Rendah",    "score": 1},
    "blue_jellyfish":                   {"level": "Sedang",    "score": 2},
    "compass_jellyfish":                {"level": "Sedang",    "score": 2},
    "lions_mane_jellyfish":             {"level": "Tinggi",    "score": 3},
    "mauve_stinger_jellyfish":          {"level": "Tinggi",    "score": 3},
    "moon_jellyfish":                   {"level": "Rendah",    "score": 1},
    "indo-pacific_man_o_war_jellyfish": {"level": "Tinggi",    "score": 3},
}

SPECIES_INFO = {
    "barrel_jellyfish": {
        "nama_ilmiah": "Rhizostoma Pulmo",
        "habitat": "Atlantik, Mediterania",
        "gejala": "Iritasi ringan pada kulit sensitif.",
        "p3k": "Bilas air laut, hindari menggosok.",
    },
    "blue_jellyfish": {
        "nama_ilmiah": "Cyanea Lamarckii",
        "habitat": "Atlantik Utara, Laut Utara",
        "gejala": "Rasa terbakar, bengkak, gatal 30-60 menit.",
        "p3k": "Bilas air laut, cabut tentakel, antihistamin.",
    },
    "compass_jellyfish": {
        "nama_ilmiah": "Chrysaora Hysoscella",
        "habitat": "Atlantik, Mediterania",
        "gejala": "Nyeri terbakar, ruam, sakit kepala.",
        "p3k": "Bilas air laut, kompres dingin. Ke dokter jika parah.",
    },
    "lions_mane_jellyfish": {
        "nama_ilmiah": "Cyanea Capillata",
        "habitat": "Arktik, Atlantik Utara",
        "gejala": "Nyeri hebat, sesak napas, kejang otot.",
        "p3k": "SEGERA ke dokter. Jangan siram air tawar.",
    },
    "mauve_stinger_jellyfish": {
        "nama_ilmiah": "Pelagia Noctiluca",
        "habitat": "Mediterania, Atlantik Timur",
        "gejala": "Nyeri intens, melepuh, demam, nyeri sendi.",
        "p3k": "SEGERA ke fasilitas medis. Kompres cuka.",
    },
    "moon_jellyfish": {
        "nama_ilmiah": "Aurelia Aurita",
        "habitat": "Laut tropis dan subtropis",
        "gejala": "Gatal ringan, kemerahan lokal.",
        "p3k": "Bilas air laut, kompres dingin.",
    },
    "indo-pacific_man_o_war_jellyfish": {
        "nama_ilmiah": "Physalia Utriculus",
        "habitat": "Samudra Hindia, Pasifik, Perairan tropis",
        "gejala": "Nyeri yang intens seperti tersengat listrik, iritasi berkepanjangan, bengkak, mual",
        "p3k": "Bilas dengan air laut, cabut tentakel dengan pinset (jangan bersentuhan langsung dengan kulit), kompres dengan air panas (40-45°C) selama 20 menit, dan segera cari bantuan medis.",
    },
}




class JellyfishClassifier:
    def __init__(self, model_path: str = "models/best.pt",
                 stats_path: str = "models/class_stats.pkl"):
        self.model_path = model_path
        self.stats_path = stats_path
        self.model = None
        self.class_names = []
        self.is_loaded = False

        # --- OOD Rejection (Mahalanobis Distance di feature space) ---
        # Masalah: classifier ini closed-set -- selalu memaksa memilih 1
        # dari 7 kelas walau input BUKAN ubur-ubur sama sekali (contoh
        # kasus: jamur pink terdeteksi sebagai Pelagia Noctiluca karena
        # kemiripan warna+bentuk dangkal). Temperature scaling TIDAK
        # menyelesaikan ini karena dia cuma mengkalibrasi confidence,
        # bukan mendeteksi apakah input berasal dari distribusi yang
        # dikenal model.
        #
        # Solusi: sebelum klasifikasi diputuskan, ukur jarak Mahalanobis
        # dari fitur (embedding) gambar ke pusat massa tiap kelas yang
        # dipelajari dari data training. Kalau jarak terdekat masih jauh
        # dari SEMUA kelas -> gambar dianggap bukan ubur-ubur, ditolak
        # SEBELUM sampai ke tahap confidence threshold biasa.
        #
        # class_means, cov_inv, distance_threshold dihitung sekali secara
        # offline lewat compute_class_stats.py dari 856 gambar training
        # yang sudah ada -- tidak perlu data baru.
        self.class_means = None
        self.cov_inv = None
        self.distance_threshold = None
        self._last_embedding = None
        self._embedding_hook_handle = None

        # Temperature Scaling — melunakkan distribusi softmax yang terlalu
        # ekstrem. Nilai > 1.0 membuat confidence lebih realistis,
        # nilai = 1.0 berarti tidak ada perubahan (softmax normal).
        # Teknik ini SAH secara matematis (lihat: Guo et al., 2017 -
        # "On Calibration of Modern Neural Networks"), berbeda dengan
        # capping yang memotong angka hasil akhir secara paksa.
        #
        # Catatan kalibrasi (data validasi bersih, 107 citra non-duplikat
        # dari training, lihat calibrate_temperature.py):
        #   T = 1.03  -> hasil kalibrasi LBFGS murni (minimal NLL),
        #                tapi confidence masih bisa mencapai 100.0% pada
        #                gambar yang sangat khas/jelas.
        #   T = 6.0   -> nilai lama, terlalu agresif, membuat confidence
        #                underconfident (rata-rata jatuh ke 58.2%, di
        #                bawah CONFIDENCE_THRESHOLD = 0.70).
        #   T = 3.0   -> KEPUTUSAN DESAIN (dipilih, bukan hasil kalibrasi
        #                statistik murni): confidence maksimal turun ke
        #                98.7% (tidak ada lagi 100.0%), rata-rata masih
        #                83.9% (tetap di atas threshold 0.70 tanpa perlu
        #                mengubah threshold), NLL 0.2161 (lebih baik dari
        #                T=6.0 yang NLL-nya 0.6011).
        self.TEMPERATURE = 4.0

        self._load()

    def _load(self):
        try:
            self.model = YOLO(self.model_path)
            self.class_names = list(self.model.names.values())
            self.is_loaded = True
            print(f"[JellyIden] Model dimuat: {self.model_path}")
            print(f"[JellyIden] Kelas: {self.class_names}")

            self._register_embedding_hook()
            self._load_class_stats()
        except Exception as e:
            print(f"[JellyIden] ERROR: {e}")
            self.is_loaded = False

    def _register_embedding_hook(self):
        """
        Pasang forward hook di layer classifier head (Classify.linear).
        Kita ambil INPUT dari layer ini (bukan output), karena itu adalah
        embedding 1280-dim hasil conv+pool+dropout, sebelum diubah jadi
        1000/7 skor kelas. Ini fitur yang dipakai untuk hitung jarak
        Mahalanobis.
        """
        target_layer = self.model.model.model[-1].linear

        def hook_fn(module, inputs, output):
            self._last_embedding = inputs[0].detach().cpu().numpy().squeeze()

        self._embedding_hook_handle = target_layer.register_forward_hook(hook_fn)

    def _load_class_stats(self):
        """
        Muat mean per kelas + inverse covariance + threshold jarak hasil
        compute_class_stats.py. Kalau file belum ada (belum dijalankan),
        fitur OOD rejection otomatis nonaktif dan sistem berjalan seperti
        sebelumnya (fallback aman, tidak crash).
        """
        try:
            with open(self.stats_path, "rb") as f:
                stats = pickle.load(f)
            self.class_means = stats["class_means"]
            self.cov_inv = stats["cov_inv"]
            self.distance_threshold = stats["distance_threshold"]
            print(f"[JellyIden] OOD stats dimuat dari: {self.stats_path} "
                  f"(threshold={self.distance_threshold:.2f})")
        except FileNotFoundError:
            print(f"[JellyIden] PERINGATAN: {self.stats_path} tidak ditemukan. "
                  f"OOD rejection (Mahalanobis) nonaktif -- jalankan "
                  f"compute_class_stats.py terlebih dahulu.")
        except Exception as e:
            print(f"[JellyIden] PERINGATAN: gagal memuat OOD stats ({e}). "
                  f"OOD rejection nonaktif.")

    def _mahalanobis_min_distance(self, embedding: np.ndarray):
        """
        Hitung jarak Mahalanobis dari embedding ke pusat massa tiap kelas,
        kembalikan jarak terkecil (kelas paling dekat). Kalau OOD stats
        belum dimuat, kembalikan None (fitur ini dilewati).
        """
        if self.class_means is None or self.cov_inv is None:
            return None

        distances = []
        for mean in self.class_means.values():
            diff = embedding - mean
            dist = np.sqrt(diff @ self.cov_inv @ diff.T)
            distances.append(dist)
        return float(min(distances))

    CONFIDENCE_THRESHOLD = 0.70

    def _apply_temperature_scaling(self, probs_softmaxed: np.ndarray) -> np.ndarray:
        # """
        # Terapkan temperature scaling pada hasil yang SUDAH softmax.

        # PENTING: result[0].probs.data dari Ultralytics SUDAH berupa hasil
        # softmax (bukan logit mentah) -- totalnya sudah = 1.0. Karena itu,
        # kita tidak bisa langsung softmax(logits/T) lagi (itu akan jadi
        # softmax dua kali dan menghasilkan distribusi seragam yang salah).

        # Solusi: ubah dulu probabilitas softmax kembali ke skala log
        # (pseudo-logit) menggunakan log(), baru terapkan temperature
        # scaling, baru softmax sekali lagi dengan benar.

        # Rumus: softmax( log(p) / T )
        # T > 1 -> distribusi lebih merata (less confident, lebih realistis)
        # T = 1 -> hasil sama seperti softmax asli
        # T < 1 -> distribusi lebih ekstrem (lebih confident)
        # """
        # Tambah epsilon kecil untuk menghindari log(0)
        eps = 1e-12
        log_probs = np.log(probs_softmaxed + eps)

        logits_tensor = torch.tensor(log_probs, dtype=torch.float32)
        scaled = logits_tensor / self.TEMPERATURE
        probs = torch.softmax(scaled, dim=0)
        return probs.numpy()

    def _single_predict(self, image_path: str):
        """
        Satu kali forward pass (tanpa Monte Carlo Dropout), lalu hasil
        probabilitas mentah dikalibrasi dengan temperature scaling.
        """
        result = self.model.predict(
            source=image_path,
            verbose=False,
        )
        raw_probs = result[0].probs.data.cpu().numpy()
        calibrated_probs = self._apply_temperature_scaling(raw_probs)
        return calibrated_probs

    def predict(self, image_path: str) -> dict:
        if not self.is_loaded:
            raise RuntimeError("Model belum dimuat.")

        start = time.time()
        mean_probs = self._single_predict(image_path)
        # _single_predict() memicu forward hook di atas, jadi setelah baris
        # ini self._last_embedding sudah terisi embedding gambar saat ini.
        embedding = self._last_embedding
        elapsed_ms = round((time.time() - start) * 1000, 2)

        top1_idx  = int(np.argmax(mean_probs))
        top1_mean = float(mean_probs[top1_idx])

        top5_idx = np.argsort(mean_probs)[::-1][:5].tolist()

        conf_pct     = round(top1_mean * 100, 1)
        conf_display = f"{conf_pct}%"

        # --- Cek OOD (Mahalanobis) SEBELUM cek confidence threshold ---
        # Ini yang menangani kasus jamur pink: walau confidence-nya di
        # atas 0.70 (karena kemiripan warna/bentuk dangkal ke Pelagia
        # Noctiluca), embedding-nya seharusnya jauh dari pusat massa
        # SEMUA kelas ubur-ubur yang sebenarnya -> ditolak di sini.
        min_dist = self._mahalanobis_min_distance(embedding)
        is_ood = (min_dist is not None
                  and self.distance_threshold is not None
                  and min_dist > self.distance_threshold)

        if is_ood:
            return {
                "is_jellyfish":       False,
                "species":            None,
                "confidence":         top1_mean,
                "confidence_pct":     f"{conf_pct}%",
                "confidence_display": conf_display,
                "pesan": "Objek tidak dikenali sebagai ubur-ubur "
                         "(fitur visual tidak sesuai morfologi ubur-ubur "
                         "manapun di sistem).",
                "ood_distance":       round(min_dist, 2),
                "ood_threshold":      round(self.distance_threshold, 2),
                "top5": [
                    {
                        "rank":            i + 1,
                        "species":         self.class_names[idx],
                        "confidence":      round(float(mean_probs[idx]), 4),
                        "confidence_pct":  f"{round(float(mean_probs[idx])*100, 1)}%",
                    }
                    for i, idx in enumerate(top5_idx)
                ],
                "waktu_ms": elapsed_ms,
            }

        if top1_mean < self.CONFIDENCE_THRESHOLD:
            return {
                "is_jellyfish":       False,
                "species":            None,
                "confidence":         top1_mean,
                "confidence_pct":     f"{conf_pct}%",
                "confidence_display": conf_display,
                "pesan": "Objek tidak dikenali sebagai ubur-ubur. "
                         "Pastikan gambar berisi ubur-ubur yang jelas.",
                "top5": [
                    {
                        "rank":            i + 1,
                        "species":         self.class_names[idx],
                        "confidence":      round(float(mean_probs[idx]), 4),
                        "confidence_pct":  f"{round(float(mean_probs[idx])*100, 1)}%",
                    }
                    for i, idx in enumerate(top5_idx)
                ],
                "waktu_ms": elapsed_ms,
            }

        species_raw = self.class_names[top1_idx]
        species_key = species_raw.lower()

        danger = DANGER_MAP.get(species_key, {"level": "Tidak diketahui", "score": 0})
        info   = SPECIES_INFO.get(species_key, {})

        top5 = [
            {
                "rank":            i + 1,
                "species":         self.class_names[idx],
                "confidence":      round(float(mean_probs[idx]), 4),
                "confidence_pct":  f"{round(float(mean_probs[idx])*100, 1)}%",
            }
            for i, idx in enumerate(top5_idx)
        ]

        return {
            "is_jellyfish":       True,
            "species":            species_raw,
            "confidence":         top1_mean,
            "confidence_pct":     f"{conf_pct}%",
            "confidence_display": conf_display,
            "danger_level":       danger["level"],
            "danger_score":       danger["score"],
            "nama_ilmiah":        info.get("nama_ilmiah", "-"),
            "habitat":            info.get("habitat", "-"),
            "gejala":             info.get("gejala", "-"),
            "p3k":                info.get("p3k", "-"),
            "ood_distance":       round(min_dist, 2) if min_dist is not None else None,
            "top5":               top5,
            "waktu_ms":           elapsed_ms,
        }