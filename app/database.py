import mysql.connector
from datetime import date

DB_CONFIG = {
    "host":     "127.0.0.1",
    "port":     3306,
    "user":     "root",
    "password": "",
    "database": "jellyiden_db",
}

def get_connection():
    return mysql.connector.connect(**DB_CONFIG)

def simpan_deteksi(species, species_display, confidence, danger_level,
                    nama_ilmiah, status="berhasil", image_path=None):
    conn = None
    cur  = None
    try:
        conn = get_connection()
        cur  = conn.cursor()
        cur.execute("""
            INSERT INTO deteksi
            (species, species_display, confidence, danger_level, nama_ilmiah, status, image_path)
            VALUES (%s, %s, %s, %s, %s, %s, %s)
        """, (species, species_display, confidence, danger_level, nama_ilmiah, status, image_path))
        conn.commit()

        cur.execute("""
            INSERT INTO statistik_harian (tanggal, total)
            VALUES (%s, 1)
            ON DUPLICATE KEY UPDATE total = total + 1
        """, (date.today(),))
        conn.commit()
    except Exception as e:
        print(f"[DB] Error simpan: {e}")
    finally:
        if cur:  cur.close()
        if conn: conn.close()

def get_history(limit=50, offset=0):
    conn = None
    cur  = None
    try:
        conn = get_connection()
        cur  = conn.cursor(dictionary=True)

        cur.execute("""
            SELECT id, species, species_display, confidence, danger_level,
                   nama_ilmiah, status, image_path, waktu_deteksi
            FROM deteksi
            ORDER BY waktu_deteksi DESC
            LIMIT %s OFFSET %s
        """, (limit, offset))
        rows = cur.fetchall()

        cur.execute("SELECT COUNT(*) as total FROM deteksi")
        total = cur.fetchone()["total"]

        for r in rows:
            r["waktu_deteksi"] = str(r["waktu_deteksi"])
            r["confidence_pct"] = round(float(r["confidence"]) * 100, 1)

        return {"items": rows, "total": total}
    except Exception as e:
        print(f"[DB] Error history: {e}")
        return {"items": [], "total": 0}
    finally:
        if cur:  cur.close()
        if conn: conn.close()

def get_stats():
    conn = None
    cur  = None
    try:
        conn = get_connection()
        cur  = conn.cursor(dictionary=True)

        # Total Scan = semua percobaan upload (berhasil + gagal)
        cur.execute("SELECT COUNT(*) as total FROM deteksi")
        total_scan = cur.fetchone()["total"]

        # Total Terdeteksi = hanya yang berhasil dikenali sebagai ubur-ubur
        cur.execute("SELECT COUNT(*) as total FROM deteksi WHERE status = 'berhasil'")
        total_deteksi = cur.fetchone()["total"]

        cur.execute("SELECT AVG(confidence) as avg_conf FROM deteksi")
        avg_conf = cur.fetchone()["avg_conf"] or 0

        # species_display/danger_level NULL untuk deteksi gagal, jadi
        # grup chart cuma diambil dari yang berhasil
        cur.execute("""
            SELECT species_display as name, COUNT(*) as total
            FROM deteksi WHERE status = 'berhasil'
            GROUP BY species_display ORDER BY total DESC
        """)
        bar_data = cur.fetchall()

        cur.execute("""
            SELECT danger_level as name, COUNT(*) as value
            FROM deteksi
            WHERE status = 'berhasil'
              AND danger_level IN ('Rendah', 'Sedang', 'Tinggi')
            GROUP BY danger_level
        """)
        pie_data = cur.fetchall()

        cur.execute("""
            SELECT tanggal as date, total
            FROM statistik_harian
            ORDER BY tanggal DESC LIMIT 7
        """)
        daily = cur.fetchall()
        daily = [{"date": str(r["date"]), "total": r["total"]} for r in daily]

        return {
            "total_scan":      total_scan,
            "total_deteksi":   total_deteksi,
            "rata_confidence": round(float(avg_conf) * 100, 1),
            "bar_data":        bar_data,
            "pie_data":        pie_data,
            "daily":           daily,
        }
    except Exception as e:
        print(f"[DB] Error stats: {e}")
        return {
            "total_scan": 0, "total_deteksi": 0,
            "rata_confidence": 0,
            "bar_data": [], "pie_data": [], "daily": [],
        }
    finally:
        if cur:  cur.close()
        if conn: conn.close()