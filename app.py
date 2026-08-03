# Backend prediksi ketinggian air - konsisten dengan notebook training.
# Model MENGELUARKAN TINGGI AIR (cm). Frontend tidak perlu konversi 50 - jarak lagi.
import datetime, json, os, urllib.parse, urllib.request

import numpy as np
import tensorflow as tf
from flask import Flask, jsonify, request
from flask_cors import CORS

CFG = json.load(open("config_model.json"))
WINDOW_SIZE      = CFG["window_size"]
N_OUTPUT         = CFG["n_output"]
MENIT_OUTPUT     = CFG["menit_output"]
RESAMPLE_SECONDS = CFG["resample_seconds"]
RAW_INTERVAL     = max(1, CFG["raw_interval_seconds"])
DELTA_SCALE      = CFG["delta_scale"]
T_AMAN           = CFG["threshold_aman_max"]
T_WASPADA        = CFG["threshold_waspada_max"]
VALUE_FIELD      = CFG.get("value_field", "ketinggian")
HORIZON_MINUTES  = CFG.get("horizon_minutes", 15)

BLOK         = max(1, RESAMPLE_SECONDS // RAW_INTERVAL)
BUTUH_MENTAH = WINDOW_SIZE * BLOK
FIREBASE_DB_URL = os.environ.get(
    "FIREBASE_DB_URL",
    "https://monitoring-rob-pelabuhanratu-default-rtdb.asia-southeast1.firebasedatabase.app/",
)
model = tf.keras.models.load_model(CFG["model_path"], compile=False)
app = Flask(__name__)
CORS(app)


def status_dari(cm):
    if cm <= T_AMAN:
        return "AMAN"
    if cm <= T_WASPADA:
        return "WASPADA"
    return "BAHAYA"


def ke_angka(items):
    out = []
    for it in items:
        if isinstance(it, dict):
            it = it.get(VALUE_FIELD)
        if it is None:
            continue
        try:
            out.append(float(it))
        except (TypeError, ValueError):
            continue
    return out


def tarik_dari_firebase(n):
    if not FIREBASE_DB_URL:
        return []
    q = urllib.parse.urlencode({"orderBy": '"$key"', "limitToLast": n})
    for node in ("History", ""):
        url = f"{FIREBASE_DB_URL}/{node}.json?{q}" if node else f"{FIREBASE_DB_URL}/.json?{q}"
        try:
            with urllib.request.urlopen(url, timeout=30) as r:
                data = json.loads(r.read().decode("utf-8"))
        except Exception:
            continue
        if isinstance(data, dict):
            data = [data[k] for k in sorted(data) if isinstance(data[k], dict)]
        nilai = ke_angka(data or [])
        if nilai:
            return nilai
    return []


def ke_grid(nilai_mentah):
    # Rata-ratakan pembacaan mentah menjadi WINDOW_SIZE langkah.
    arr = np.asarray(nilai_mentah, dtype="float32").ravel()
    if len(arr) >= BUTUH_MENTAH:
        return arr[-BUTUH_MENTAH:].reshape(WINDOW_SIZE, BLOK).mean(axis=1)
    if len(arr) >= WINDOW_SIZE:      # sudah di grid, atau data agak kurang
        return arr[-WINDOW_SIZE:]
    return None


def prediksi(grid):
    anchor = float(grid[-1])
    x = ((grid - anchor) / DELTA_SCALE).reshape(1, WINDOW_SIZE, 1)
    return model.predict(x, verbose=0)[0] * DELTA_SCALE + anchor


@app.get("/health")
def health():
    return jsonify(status="ok", window_size=WINDOW_SIZE, butuh_mentah=BUTUH_MENTAH,
                   horizon_menit=HORIZON_MINUTES, keluaran="tinggi_air_cm")


@app.post("/predict")
def predict():
    body = request.get_json(silent=True) or {}
    nilai = ke_angka(body.get("history") or [])
    sumber = "request"
    if not nilai:
        nilai = tarik_dari_firebase(BUTUH_MENTAH)
        sumber = "firebase"
    if not nilai:
        return jsonify(success=False,
                       error="Tidak ada data riwayat. Kirim 'history' atau set FIREBASE_DB_URL."), 400

    grid = ke_grid(nilai)
    if grid is None:
        return jsonify(success=False,
                       error=f"Riwayat kurang. Butuh minimal {BUTUH_MENTAH} pembacaan mentah "
                             f"(~{BUTUH_MENTAH * RAW_INTERVAL / 60:.0f} menit), "
                             f"diterima {len(nilai)}."), 400

    kurva = prediksi(grid)
    sekarang = float(grid[-1])
    t15 = float(kurva[-1])

    return jsonify(
        success=True,
        sumber_data=sumber,
        ketinggian_sekarang=round(sekarang, 2),
        status_sekarang=status_dari(sekarang),
        prediksi_t15_menit=round(t15, 2),
        status_prediksi=status_dari(t15),
        perubahan_cm=round(t15 - sekarang, 2),
        puncak_cm=round(float(kurva.max()), 2),
        puncak_menit=float(MENIT_OUTPUT[int(kurva.argmax())]),
        data_dipadatkan=len(nilai),
        waktu_server=datetime.datetime.now().isoformat(timespec="seconds"),
        kurva=[{"menit": float(m), "tinggi_cm": round(float(v), 2),
                "status": status_dari(float(v))}
               for m, v in zip(MENIT_OUTPUT, kurva)],
    )


if __name__ == "__main__":
    print(f"Butuh {BUTUH_MENTAH} pembacaan mentah (~{BUTUH_MENTAH * RAW_INTERVAL / 60:.0f} menit)")
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)))
