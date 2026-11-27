-- Buat database
CREATE DATABASE IF NOT EXISTS Jellyden_db;
USE Jellyden_db;

-- Tabel riwayat deteksi
CREATE TABLE IF NOT EXISTS deteksi (
    id            INT AUTO_INCREMENT PRIMARY KEY,
    species       VARCHAR(100) NOT NULL,
    species_display VARCHAR(100) NOT NULL,
    confidence    FLOAT NOT NULL,
    danger_level  VARCHAR(20) NOT NULL,
    nama_ilmiah   VARCHAR(100),
    waktu_deteksi DATETIME DEFAULT CURRENT_TIMESTAMP
);

-- Tabel statistik harian (opsional, untuk grafik 7 hari)
CREATE TABLE IF NOT EXISTS statistik_harian (
    id      INT AUTO_INCREMENT PRIMARY KEY,
    tanggal DATE NOT NULL UNIQUE,
    total   INT DEFAULT 0
);

ALTER TABLE deteksi
  MODIFY species VARCHAR(100) NULL,
  MODIFY species_display VARCHAR(100) NULL,
  MODIFY danger_level VARCHAR(20) NULL,
  ADD COLUMN status ENUM('berhasil','gagal') NOT NULL DEFAULT 'berhasil' AFTER nama_ilmiah;