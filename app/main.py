from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
import uvicorn, uuid, os, shutil
from app.detector import JellyfishClassifier
from app.database import simpan_deteksi, get_stats, get_history

app = FastAPI(title="Jellyden API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://localhost:3000"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# uploads/tmp -> tempat sementara sebelum diproses
# uploads/history -> gambar permanen yang sudah pernah dideteksi, dipakai
# untuk ditampilkan di halaman History
os.makedirs("uploads/tmp", exist_ok=True)
os.makedirs("uploads/history", exist_ok=True)

# Expose folder uploads/history sebagai file statis agar frontend bisa
# menampilkan gambar lewat URL, contoh: /uploads/history/<file_id>.jpg
app.mount("/uploads", StaticFiles(directory="uploads"), name="uploads")

classifier = JellyfishClassifier(model_path="models/best.pt")


@app.get("/")
def root():
    return {"status": "Jellyden API aktif", "versi": "1.0.0"}


@app.get("/health")
def health():
    return {
        "status": "ok",
        "model_loaded": classifier.is_loaded,
    }


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    # Validasi format
    allowed = {"image/jpeg", "image/png", "image/webp", "image/jpg"}
    if file.content_type not in allowed:
        raise HTTPException(400, f"Format tidak didukung: {file.content_type}")

    # Simpan file sementara untuk diproses model
    file_id = str(uuid.uuid4())
    ext = file.filename.rsplit(".", 1)[-1]
    tmp_path = f"uploads/tmp/{file_id}.{ext}"

    contents = await file.read()
    with open(tmp_path, "wb") as f:
        f.write(contents)

    history_filename = f"{file_id}.{ext}"
    history_path = f"uploads/history/{history_filename}"

    try:
        result = classifier.predict(tmp_path)

        # Pindahkan gambar ke folder permanen supaya bisa dilihat lagi
        # di halaman History, baik untuk deteksi yang berhasil maupun gagal
        shutil.copy(tmp_path, history_path)

        status = "berhasil" if result.get("is_jellyfish") else "gagal"

        simpan_deteksi(
            species         = result.get("species"),
            species_display = result.get("species"),
            confidence      = result["confidence"],
            danger_level    = result.get("danger_level"),
            nama_ilmiah     = result.get("nama_ilmiah"),
            status          = status,
            image_path      = f"history/{history_filename}",
        )
    except Exception as e:
        raise HTTPException(500, f"Prediksi gagal: {str(e)}")
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)

    return result


@app.get("/species")
def get_species():
    return {"species": classifier.class_names}


@app.get("/stats")
def get_stats_endpoint():
    return get_stats()


@app.get("/history")
def get_history_endpoint(limit: int = 50, offset: int = 0):
    return get_history(limit=limit, offset=offset)


if __name__ == "__main__":
    uvicorn.run("app.main:app", host="0.0.0.0", port=8000, reload=True)