"""
PatchCore Engine (docs/patchcore_engine.md)

Learns a memory bank of normal patch embeddings from "good" images using a
frozen ResNet-18 backbone. Anomaly score = distance to nearest normal patch.
No defect labels needed — trained only on good images.

Usage:
    from patchcore_engine import PatchCoreTrainer, PatchCoreScorer, detect_category

    # Training (offline, once per category)
    trainer = PatchCoreTrainer()
    trainer.fit(Path("data/MANUFACTURING_DEFECTS/1_PCB_Solder/good"),
                Path("data/models/patchcore_PCB_Solder.pkl"))

    # Inference
    scorer = PatchCoreScorer(Path("data/models/patchcore_PCB_Solder.pkl"))
    result = scorer.score(img_bgr)
    # result: {anomaly_score, is_anomalous, anomaly_map, heatmap_bgr, threshold}
"""

import logging
import pickle
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

logger = logging.getLogger(__name__)

# ── Category → model file mapping ──────────────────────────────────────────
CATEGORY_MODEL_MAP = {
    "PCB_Solder":          "patchcore_PCB_Solder.pkl",
    "Display_Glass":       "patchcore_Display_Glass.pkl",
    "Mechanical_Housing":  "patchcore_Mechanical_Housing.pkl",
}

CATEGORY_ALIASES = {
    # folder prefixes → canonical category
    "1_pcb_solder":        "PCB_Solder",
    "pcb":                 "PCB_Solder",
    "solder":              "PCB_Solder",
    "2_display_glass":     "Display_Glass",
    "display":             "Display_Glass",
    "glass":               "Display_Glass",
    "3_mechanical":        "Mechanical_Housing",
    "mechanical":          "Mechanical_Housing",
    "housing":             "Mechanical_Housing",
    "grid":                "Display_Glass",   # MVTec grid → Display category
    "transistor":          "PCB_Solder",
    "cable":               "Mechanical_Housing",
    "screw":               "Mechanical_Housing",
}

MODELS_DIR = Path(__file__).parent.parent / "data" / "models"

# Per-category anomaly score thresholds (set from eval data; tunable)
CATEGORY_THRESHOLDS: dict[str, float] = {
    "PCB_Solder":          0.35,
    "Display_Glass":       0.30,
    "Mechanical_Housing":  0.32,
    "default":             0.33,
}


# ── Lazy torch import ───────────────────────────────────────────────────────

def _import_torch():
    try:
        import torch
        import torchvision.models as models
        import torchvision.transforms as T
        return torch, models, T
    except ImportError:
        raise ImportError(
            "PatchCore requires PyTorch. Install with:\n"
            "  pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu"
        )


def _import_sklearn():
    try:
        from sklearn.neighbors import NearestNeighbors
        return NearestNeighbors
    except ImportError:
        raise ImportError(
            "PatchCore requires scikit-learn. Install with:\n"
            "  pip install scikit-learn>=1.3.0"
        )


# ── Feature extractor ───────────────────────────────────────────────────────

class _FeatureExtractor:
    """Frozen ResNet-18 that returns concatenated layer2 + layer3 features."""

    IMG_SIZE   = (224, 224)
    LAYERS     = ["layer2", "layer3"]
    PATCH_SIZE = 3   # neighbourhood aggregation kernel

    def __init__(self):
        torch, models, T = _import_torch()
        self.torch  = torch
        net = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        net.eval()
        # Remove classification head; keep up to layer3
        self._layer2 = torch.nn.Sequential(*list(net.children())[:6])  # → 28×28×128
        self._layer3 = torch.nn.Sequential(*list(net.children())[:7])  # → 14×14×256
        for p in list(self._layer2.parameters()) + list(self._layer3.parameters()):
            p.requires_grad_(False)
        self._transform = T.Compose([
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406],
                        std=[0.229, 0.224, 0.225]),
        ])

    def _preprocess(self, img_bgr: np.ndarray):
        rgb = cv2.cvtColor(cv2.resize(img_bgr, self.IMG_SIZE), cv2.COLOR_BGR2RGB)
        return self._transform(rgb).unsqueeze(0)   # (1, 3, 224, 224)

    def extract(self, img_bgr: np.ndarray) -> np.ndarray:
        """Return (N_patches, D) patch embedding matrix for one image."""
        with self.torch.no_grad():
            t  = self._preprocess(img_bgr)
            f2 = self._layer2(t)   # (1, 128, 28, 28)
            f3 = self._layer3(t)   # (1, 256, 14, 14)
            # Upsample f3 to match f2 spatial size
            f3_up = self.torch.nn.functional.interpolate(
                f3, size=f2.shape[-2:], mode="bilinear", align_corners=False
            )
            features = self.torch.cat([f2, f3_up], dim=1)  # (1, 384, 28, 28)
            # Average-pool over PATCH_SIZE neighbourhood
            features = self.torch.nn.functional.avg_pool2d(
                features, kernel_size=self.PATCH_SIZE,
                stride=1, padding=self.PATCH_SIZE // 2
            )
        B, C, H, W = features.shape
        return features.squeeze(0).permute(1, 2, 0).reshape(-1, C).numpy()  # (H*W, C)

    def spatial_shape(self) -> tuple[int, int]:
        """Return (H, W) of the patch grid (28×28 for ResNet-18)."""
        return 28, 28


# ── Coreset subsampling ──────────────────────────────────────────────────────

def _greedy_coreset(embeddings: np.ndarray, ratio: float = 0.10) -> np.ndarray:
    """Greedy k-center coreset: keep `ratio` fraction of patches.
    Returns selected row indices."""
    n   = len(embeddings)
    k   = max(1, int(n * ratio))
    rng = np.random.default_rng(42)
    selected = [int(rng.integers(n))]
    # Distance to nearest selected point for each row
    min_dist = np.full(n, np.inf)

    for _ in range(k - 1):
        d = np.linalg.norm(embeddings - embeddings[selected[-1]], axis=1)
        min_dist = np.minimum(min_dist, d)
        selected.append(int(np.argmax(min_dist)))

    logger.debug("Coreset: %d → %d patches (%.1f%%)", n, len(selected), ratio * 100)
    return np.array(selected)


# ── PatchCoreTrainer ─────────────────────────────────────────────────────────

class PatchCoreTrainer:
    """Build a PatchCore memory bank from a folder of good images."""

    BACKBONE      = "resnet18"
    LAYERS        = ["layer2", "layer3"]
    PATCH_SIZE    = 3
    CORESET_RATIO = 0.10
    IMG_SIZE      = (224, 224)

    def __init__(self):
        self._extractor = None   # lazy init to avoid torch import at module level

    def _get_extractor(self) -> _FeatureExtractor:
        if self._extractor is None:
            self._extractor = _FeatureExtractor()
        return self._extractor

    def fit(self, good_images_dir: Path, save_path: Path) -> dict:
        """Load all good images, extract patch embeddings, apply coreset, save .pkl.

        Args:
            good_images_dir: path to directory containing good .jpg/.png images
            save_path:       path to write .pkl memory bank

        Returns metadata dict: {n_images, n_patches, embedding_dim, coreset_size}
        """
        ext   = self._get_extractor()
        imgs  = sorted(list(good_images_dir.glob("*.jpg")) +
                       list(good_images_dir.glob("*.png")) +
                       list(good_images_dir.glob("*.bmp")))

        if not imgs:
            raise ValueError(f"No images found in {good_images_dir}")

        logger.info("PatchCore training: %d images from %s", len(imgs), good_images_dir)
        all_patches = []
        for p in imgs:
            img = cv2.imread(str(p))
            if img is None:
                logger.warning("Skipping unreadable: %s", p)
                continue
            patches = ext.extract(img)  # (784, 384) for 28×28 grid
            all_patches.append(patches)

        all_patches = np.vstack(all_patches)  # (N_total, D)
        logger.info("Total patches: %d  dim: %d", all_patches.shape[0], all_patches.shape[1])

        idx     = _greedy_coreset(all_patches, self.CORESET_RATIO)
        bank    = all_patches[idx]
        sp      = ext.spatial_shape()

        save_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "memory_bank":    bank,
            "embedding_dim":  bank.shape[1],
            "spatial_shape":  sp,
            "n_images":       len(imgs),
            "n_patches_total": len(all_patches),
            "coreset_size":   len(bank),
            "threshold":      CATEGORY_THRESHOLDS["default"],
        }
        with open(save_path, "wb") as f:
            pickle.dump(payload, f)

        logger.info("Memory bank saved: %s  (%d patches)", save_path, len(bank))
        return {
            "n_images":      len(imgs),
            "n_patches":     len(all_patches),
            "embedding_dim": bank.shape[1],
            "coreset_size":  len(bank),
        }


# ── PatchCoreScorer ──────────────────────────────────────────────────────────

class PatchCoreScorer:
    """Score a new image against a pre-built PatchCore memory bank."""

    def __init__(self, memory_bank_path: Path):
        if not memory_bank_path.exists():
            raise FileNotFoundError(f"PatchCore model not found: {memory_bank_path}")

        with open(memory_bank_path, "rb") as f:
            payload = pickle.load(f)

        self._bank     = payload["memory_bank"]      # (K, D) float32
        self._sp       = payload["spatial_shape"]    # (H, W)
        self._threshold = payload.get("threshold", CATEGORY_THRESHOLDS["default"])
        self._extractor = _FeatureExtractor()

        # Build NearestNeighbors index
        NearestNeighbors = _import_sklearn()
        self._nn = NearestNeighbors(n_neighbors=1, algorithm="ball_tree", metric="euclidean")
        self._nn.fit(self._bank)
        logger.debug("PatchCoreScorer loaded: bank=%s sp=%s", self._bank.shape, self._sp)

    def set_threshold(self, threshold: float):
        self._threshold = threshold

    @classmethod
    def load(cls, category: str, models_dir: Path = MODELS_DIR) -> "PatchCoreScorer":
        """Load scorer by category name. Raises FileNotFoundError if not trained."""
        fname = CATEGORY_MODEL_MAP.get(category, f"patchcore_{category}.pkl")
        return cls(models_dir / fname)

    def score(self, img: np.ndarray) -> dict:
        """Score one BGR image.

        Returns:
            anomaly_score  float  — max patch distance (higher = more anomalous)
            is_anomalous   bool   — score > threshold
            anomaly_map    ndarray (H, W) — per-patch distances resized to img dims
            heatmap_bgr    ndarray (H, W, 3) — jet colormap for UI overlay
            threshold      float  — threshold used
        """
        patches = self._extractor.extract(img)          # (784, D)
        dists, _ = self._nn.kneighbors(patches)         # (784, 1)
        dists   = dists.squeeze(1)                      # (784,)

        H, W    = self._sp
        dist_map = dists.reshape(H, W).astype(np.float32)

        # Resize anomaly map to input image size
        h_img, w_img = img.shape[:2]
        amap_resized = cv2.resize(dist_map, (w_img, h_img), interpolation=cv2.INTER_LINEAR)

        score = float(np.max(dists))   # max-pooling global score

        # Jet heatmap overlay
        norm = cv2.normalize(amap_resized, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        jet  = cv2.applyColorMap(norm, cv2.COLORMAP_JET)
        overlay = cv2.addWeighted(img, 0.55, jet, 0.45, 0)

        logger.debug("PatchCore score=%.4f threshold=%.4f anomalous=%s",
                     score, self._threshold, score > self._threshold)

        return {
            "anomaly_score":  round(score, 5),
            "is_anomalous":   score > self._threshold,
            "anomaly_map":    amap_resized,
            "heatmap_bgr":    overlay,
            "threshold":      self._threshold,
            "source":         "patchcore",
        }


# ── Category detection helper ────────────────────────────────────────────────

def detect_category(filename: str, vlm_result=None) -> str:
    """Infer category from filename prefix or VLM defect type.

    Returns one of: PCB_Solder, Display_Glass, Mechanical_Housing, or 'default'.
    """
    name_lower = Path(filename).stem.lower()

    # 1. Check filename against known aliases
    for key, cat in CATEGORY_ALIASES.items():
        if key in name_lower:
            return cat

    # 2. Check VLM defect type
    if vlm_result is not None:
        jenis = (getattr(vlm_result, "jenis_cacat", None) or "").lower()
        if any(k in jenis for k in ("solder", "pcb", "bridge", "joint", "pad")):
            return "PCB_Solder"
        if any(k in jenis for k in ("crack", "glass", "display", "panel", "bubble", "grid")):
            return "Display_Glass"
        if any(k in jenis for k in ("screw", "housing", "connector", "cable", "gap")):
            return "Mechanical_Housing"

    logger.debug("detect_category: no match for '%s' — using default", filename)
    return "default"


# ── CV anomaly compatible wrapper ────────────────────────────────────────────

def score_with_patchcore_or_fallback(
    img: np.ndarray,
    filename: str = "",
    vlm_result=None,
    models_dir: Path = MODELS_DIR,
) -> dict:
    """Try PatchCore for the detected category; fall back to cv_anomaly on any error.

    Returns a dict compatible with cv_anomaly.score_image() output plus
    optional extra keys (heatmap_bgr, source).
    """
    category = detect_category(filename, vlm_result)
    try:
        scorer = PatchCoreScorer.load(category, models_dir=models_dir)
        return scorer.score(img)
    except FileNotFoundError:
        logger.debug("PatchCore model not found for '%s' — using cv_anomaly fallback", category)
    except Exception as exc:
        logger.warning("PatchCore scoring failed (%s) — using cv_anomaly fallback: %s", category, exc)

    # Fallback
    from cv_anomaly import score_image
    result = score_image(img)
    result["source"] = "cv_anomaly_fallback"
    return result
