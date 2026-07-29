"""
Image Ingestion Module
Simulates production line camera sensor via:
  1. Folder Watchdog  : monitors watchdog_inbox/ directory in real time
  2. REST API Endpoint: accepts image uploads via HTTP POST (Flask)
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

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [INGESTION] %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff"}
DEFAULT_WATCH_DIR = Path(__file__).parent.parent / "watchdog_inbox"


def compute_md5(file_path: Path) -> str:
    """Compute MD5 hash of a file for deduplication."""
    hasher = hashlib.md5()
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def build_image_metadata(file_path: Path) -> dict:
    """Build metadata payload from an incoming image file."""
    stat = file_path.stat()
    return {
        "filename": file_path.name,
        "filepath": str(file_path.resolve()),
        "extension": file_path.suffix.lower(),
        "size_bytes": stat.st_size,
        "md5": compute_md5(file_path),
        "ingested_at": datetime.utcnow().isoformat() + "Z",
    }


class ImageCreatedHandler(FileSystemEventHandler):
    """Handler called whenever a new file is created in watchdog_inbox/.
    Forwards metadata to the pipeline via the on_new_image callback."""

    def __init__(self, on_new_image: Callable[[dict], None], debounce_sec: float = 0.5):
        super().__init__()
        self._on_new_image = on_new_image
        self._debounce = debounce_sec
        self._seen: set[str] = set()  # track MD5 for deduplication

    def on_created(self, event: FileCreatedEvent):
        if event.is_directory:
            return

        path = Path(event.src_path)
        if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            logger.debug("File ignored (not an image): %s", path.name)
            return

        # Wait for file to finish writing
        time.sleep(self._debounce)

        if not path.exists():
            return

        try:
            metadata = build_image_metadata(path)
        except Exception as exc:
            logger.error("Failed to read metadata for %s: %s", path.name, exc)
            return

        if metadata["md5"] in self._seen:
            logger.warning("Duplicate detected, skipping: %s", path.name)
            return

        self._seen.add(metadata["md5"])
        logger.info(
            "New image received: %s (%.1f KB)",
            metadata["filename"],
            metadata["size_bytes"] / 1024,
        )
        self._on_new_image(metadata)


class FolderWatchdog:
    """Manages a watchdog Observer for a directory.
    Use as a context manager or call start()/stop() manually."""

    def __init__(
        self,
        watch_dir: Optional[Path] = None,
        on_new_image: Optional[Callable[[dict], None]] = None,
    ):
        self.watch_dir = watch_dir or DEFAULT_WATCH_DIR
        self.watch_dir.mkdir(parents=True, exist_ok=True)
        self._callback = on_new_image or self._default_callback
        self._observer: Optional[Observer] = None

    def start(self):
        if self._observer and self._observer.is_alive():
            logger.warning("Watchdog is already running.")
            return

        handler = ImageCreatedHandler(on_new_image=self._callback)
        self._observer = Observer()
        self._observer.schedule(handler, str(self.watch_dir), recursive=False)
        self._observer.start()
        logger.info("Watchdog active, monitoring: %s", self.watch_dir)

    def stop(self):
        if self._observer:
            self._observer.stop()
            self._observer.join()
            logger.info("Watchdog stopped.")

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, *_):
        self.stop()

    @staticmethod
    def _default_callback(metadata: dict):
        logger.info("Default callback -- metadata received: %s", metadata)


def create_ingestion_api(on_new_image: Callable[[dict], None], host: str = "0.0.0.0", port: int = 5050):
    """Run a small Flask API to accept image uploads via HTTP POST.
    Endpoint: POST /ingest  (multipart/form-data, field: 'image')
    Runs in a separate thread to avoid blocking the main process."""
    try:
        from flask import Flask, request, jsonify
    except ImportError:
        logger.error("Flask is not installed. Run: pip install flask")
        return None

    app = Flask("ingestion_api")

    UPLOAD_DIR = DEFAULT_WATCH_DIR / "api_uploads"
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

    @app.route("/ingest", methods=["POST"])
    def ingest():
        if "image" not in request.files:
            return jsonify({"error": "Field 'image' not found"}), 400

        file = request.files["image"]
        if not file.filename:
            return jsonify({"error": "Empty filename"}), 400

        ext = Path(file.filename).suffix.lower()
        if ext not in SUPPORTED_EXTENSIONS:
            return jsonify({"error": f"Unsupported format: {ext}"}), 415

        timestamp = datetime.utcnow().strftime("%Y%m%d_%H%M%S_%f")
        save_path = UPLOAD_DIR / f"{timestamp}{ext}"
        file.save(save_path)

        try:
            metadata = build_image_metadata(save_path)
        except Exception as exc:
            return jsonify({"error": str(exc)}), 500

        logger.info("API upload received: %s", metadata["filename"])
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
    logger.info("Ingestion API running at http://%s:%d/ingest", host, port)
    return app


# CLI Entry Point
if __name__ == "__main__":
    print("=" * 60)
    print("  VLM Defect Triage -- Image Ingestion Service")
    print("=" * 60)
    print(f"  Monitoring folder: {DEFAULT_WATCH_DIR}")
    print("  Press Ctrl+C to stop.\n")

    def demo_callback(meta: dict):
        print(f"\n[DEMO] Image received by pipeline:\n  {meta}\n")

    with FolderWatchdog(on_new_image=demo_callback):
        try:
            while True:
                time.sleep(1)
        except KeyboardInterrupt:
            print("\nStopped by user.")
