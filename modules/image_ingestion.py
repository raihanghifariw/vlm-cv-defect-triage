"""
Fase 1.1 - Image Ingestion Module
Simulasi sensor kamera lini produksi via:
  1. Folder Watchdog  : monitor direktori watchdog_inbox/ secara real-time
  2. REST API Endpoint: terima upload gambar via HTTP POST (Flask)
"""

import os
import time
import logging
import threading
import hashlib
from pathlib import Path
from datetime import datetime
from typing import Callable, Optional

from watchdog.observers import Observer
from watchdog.events import FileSystemEventHandler, FileCreatedEvent

# ── Logger ──────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [INGESTION] %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

# ── Konstanta ────────────────────────────────────────────────────────────────
SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff"}
DEFAULT_WATCH_DIR = Path(__file__).parent.parent / "watchdog_inbox"


# ── Helper ───────────────────────────────────────────────────────────────────
def compute_md5(file_path: Path) -> str:
    """Hitung MD5 hash file untuk deduplikasi."""
    hasher = hashlib.md5()
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def build_image_metadata(file_path: Path) -> dict:
    """Bangun metadata payload dari file gambar yang masuk."""
    stat = file_path.stat()
    return {
        "filename": file_path.name,
        "filepath": str(file_path.resolve()),
        "extension": file_path.suffix.lower(),
        "size_bytes": stat.st_size,
        "md5": compute_md5(file_path),
        "ingested_at": datetime.utcnow().isoformat() + "Z",
    }


# ── Watchdog Event Handler ────────────────────────────────────────────────────
class ImageCreatedHandler(FileSystemEventHandler):
    """
    Handler yang dipanggil tiap kali file baru dibuat di watchdog_inbox/.
    Callback `on_new_image` akan meneruskan metadata ke pipeline berikutnya.
    """

    def __init__(self, on_new_image: Callable[[dict], None], debounce_sec: float = 0.5):
        super().__init__()
        self._on_new_image = on_new_image
        self._debounce = debounce_sec
        self._seen: set[str] = set()  # track MD5 untuk deduplikasi

    def on_created(self, event: FileCreatedEvent):
        if event.is_directory:
            return

        path = Path(event.src_path)
        if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            logger.debug("File diabaikan (bukan gambar): %s", path.name)
            return

        # Tunggu file selesai ditulis
        time.sleep(self._debounce)

        if not path.exists():
            return

        try:
            metadata = build_image_metadata(path)
        except Exception as exc:
            logger.error("Gagal membaca metadata %s: %s", path.name, exc)
            return

        if metadata["md5"] in self._seen:
            logger.warning("Duplikat terdeteksi, dilewati: %s", path.name)
            return

        self._seen.add(metadata["md5"])
        logger.info(
            "Gambar baru masuk: %s (%.1f KB)",
            metadata["filename"],
            metadata["size_bytes"] / 1024,
        )
        self._on_new_image(metadata)


# ── Watchdog Manager ─────────────────────────────────────────────────────────
class FolderWatchdog:
    """
    Kelola Observer watchdog untuk direktori tertentu.
    Gunakan sebagai context manager atau panggil start()/stop() secara manual.
    """

    def __init__(
        self,
        watch_dir: Optional[Path] = None,
        on_new_image: Optional[Callable[[dict], None]] = None,
    ):
        self.watch_dir = watch_dir or DEFAULT_WATCH_DIR
        self.watch_dir.mkdir(parents=True, exist_ok=True)
        self._callback = on_new_image or self._default_callback
        self._observer: Optional[Observer] = None

    # ── Lifecycle ─────────────────────────────────────────────────────────────
    def start(self):
        if self._observer and self._observer.is_alive():
            logger.warning("Watchdog sudah berjalan.")
            return

        handler = ImageCreatedHandler(on_new_image=self._callback)
        self._observer = Observer()
        self._observer.schedule(handler, str(self.watch_dir), recursive=False)
        self._observer.start()
        logger.info("Watchdog aktif, memantau: %s", self.watch_dir)

    def stop(self):
        if self._observer:
            self._observer.stop()
            self._observer.join()
            logger.info("Watchdog dihentikan.")

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, *_):
        self.stop()

    # ── Default callback (log only) ───────────────────────────────────────────
    @staticmethod
    def _default_callback(metadata: dict):
        logger.info("Callback default - metadata diterima: %s", metadata)


# ── Flask API Endpoint (opsional, mode alternatif) ────────────────────────────
def create_ingestion_api(on_new_image: Callable[[dict], None], host: str = "0.0.0.0", port: int = 5050):
    """
    Jalankan Flask API kecil untuk menerima upload gambar via HTTP POST.
    Endpoint: POST /ingest  (multipart/form-data, field: 'image')
    Jalankan di thread terpisah agar tidak memblokir proses utama.
    """
    try:
        from flask import Flask, request, jsonify
    except ImportError:
        logger.error("Flask tidak terinstal. Jalankan: pip install flask")
        return None

    app = Flask("ingestion_api")

    UPLOAD_DIR = DEFAULT_WATCH_DIR / "api_uploads"
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

    @app.route("/ingest", methods=["POST"])
    def ingest():
        if "image" not in request.files:
            return jsonify({"error": "Field 'image' tidak ditemukan"}), 400

        file = request.files["image"]
        if not file.filename:
            return jsonify({"error": "Nama file kosong"}), 400

        ext = Path(file.filename).suffix.lower()
        if ext not in SUPPORTED_EXTENSIONS:
            return jsonify({"error": f"Format tidak didukung: {ext}"}), 415

        timestamp = datetime.utcnow().strftime("%Y%m%d_%H%M%S_%f")
        save_path = UPLOAD_DIR / f"{timestamp}{ext}"
        file.save(save_path)

        try:
            metadata = build_image_metadata(save_path)
        except Exception as exc:
            return jsonify({"error": str(exc)}), 500

        logger.info("API upload diterima: %s", metadata["filename"])
        threading.Thread(target=on_new_image, args=(metadata,), daemon=True).start()

        return jsonify({"status": "accepted", "metadata": metadata}), 202

    @app.route("/health", methods=["GET"])
    def health():
        return jsonify({"status": "ok", "watch_dir": str(DEFAULT_WATCH_DIR)}), 200

    thread = threading.Thread(
        target=lambda: app.run(host=host, port=port, debug=False, use_reloader=False),
        daemon=True,
    )
    thread.start()
    logger.info("Ingestion API berjalan di http://%s:%d/ingest", host, port)
    return app


# ── CLI Entry Point ───────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 60)
    print("  VLM Defect Triage — Image Ingestion Service")
    print("=" * 60)
    print(f"  Memantau folder: {DEFAULT_WATCH_DIR}")
    print("  Tekan Ctrl+C untuk berhenti.\n")

    def demo_callback(meta: dict):
        print(f"\n[DEMO] Gambar diterima pipeline:\n  {meta}\n")

    with FolderWatchdog(on_new_image=demo_callback):
        try:
            while True:
                time.sleep(1)
        except KeyboardInterrupt:
            print("\nDihentikan oleh user.")
