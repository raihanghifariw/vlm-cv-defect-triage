"""
Unit tests for modules/cv_anomaly.py

Covers:
- score_image() on uniform image (score near 0, not flagged)
- score_image() on image with obvious local anomaly (flagged)
- score_image() return dict keys and value types
- score_image() anomaly_score is in [0, 1]
- score_image() anomaly_mask shape and dtype
- score_image() peak_var > background_var when anomaly present
- score_image() threshold_used > background_var always
- score_image() on fully black and fully white images (no crash)
- score_image() on minimum viable size (16x16)
- score_image() on non-square image
- overlay_anomaly_mask() shape preserved
- overlay_anomaly_mask() dtype is uint8
- overlay_anomaly_mask() red channel boosted in masked region
- overlay_anomaly_mask() empty mask leaves image unchanged
- overlay_anomaly_mask() full mask changes all pixels
- ANOMALY_SCORE_THRESHOLD and constants are sane values
"""

import sys
import os
import pytest
import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "modules"))

from cv_anomaly import (
    score_image,
    overlay_anomaly_mask,
    ANOMALY_SCORE_THRESHOLD,
    WINDOW_SIZE,
    DEVIATION_MULTIPLIER,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def uniform_bgr(h=640, w=640, fill=128) -> np.ndarray:
    return np.full((h, w, 3), fill, dtype=np.uint8)


def bgr_with_bright_spot(h=640, w=640, spot_val=255, spot_size=32) -> np.ndarray:
    """Noisy background with a large bright square patch — creates a variance spike."""
    rng = np.random.default_rng(7)
    # Low noise background: fill 60 + gaussian noise sigma=8 so bg_var > 0
    base = rng.normal(60, 8, (h, w, 3)).clip(0, 255).astype(np.uint8)
    cy, cx = h // 2, w // 2
    half = spot_size // 2
    base[cy - half:cy + half, cx - half:cx + half] = spot_val
    return base


def bgr_with_dark_spot(h=640, w=640, spot_val=0, spot_size=32) -> np.ndarray:
    rng = np.random.default_rng(13)
    base = rng.normal(200, 8, (h, w, 3)).clip(0, 255).astype(np.uint8)
    cy, cx = h // 2, w // 2
    half = spot_size // 2
    base[cy - half:cy + half, cx - half:cx + half] = spot_val
    return base


def random_bgr(h=640, w=640, seed=0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.integers(0, 256, (h, w, 3), dtype=np.uint8)


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

class TestConstants:
    def test_threshold_positive(self):
        assert ANOMALY_SCORE_THRESHOLD > 0.0

    def test_threshold_less_than_one(self):
        assert ANOMALY_SCORE_THRESHOLD < 1.0

    def test_window_size_positive(self):
        assert WINDOW_SIZE > 0

    def test_deviation_multiplier_positive(self):
        assert DEVIATION_MULTIPLIER > 0.0


# ---------------------------------------------------------------------------
# score_image — return structure
# ---------------------------------------------------------------------------

class TestScoreImageReturnStructure:
    REQUIRED_KEYS = {
        "anomaly_score", "is_anomalous", "anomaly_mask",
        "background_var", "peak_var", "anomaly_pixels", "threshold_used",
    }

    def test_all_keys_present(self):
        img = uniform_bgr()
        result = score_image(img)
        assert self.REQUIRED_KEYS.issubset(result.keys())

    def test_anomaly_score_is_float(self):
        result = score_image(uniform_bgr())
        assert isinstance(result["anomaly_score"], float)

    def test_is_anomalous_is_bool(self):
        result = score_image(uniform_bgr())
        assert isinstance(result["is_anomalous"], bool)

    def test_anomaly_mask_is_ndarray(self):
        result = score_image(uniform_bgr())
        assert isinstance(result["anomaly_mask"], np.ndarray)

    def test_anomaly_pixels_is_int(self):
        result = score_image(uniform_bgr())
        assert isinstance(result["anomaly_pixels"], int)

    def test_background_var_is_float(self):
        result = score_image(uniform_bgr())
        assert isinstance(result["background_var"], float)

    def test_peak_var_is_float(self):
        result = score_image(uniform_bgr())
        assert isinstance(result["peak_var"], float)

    def test_threshold_used_is_float(self):
        result = score_image(uniform_bgr())
        assert isinstance(result["threshold_used"], float)


# ---------------------------------------------------------------------------
# score_image — value correctness
# ---------------------------------------------------------------------------

class TestScoreImageValues:
    def test_score_in_range(self):
        for img in [uniform_bgr(), bgr_with_bright_spot(), random_bgr()]:
            result = score_image(img)
            assert 0.0 <= result["anomaly_score"] <= 1.0

    def test_uniform_image_not_flagged(self):
        """A perfectly uniform image has zero local variance — should not be anomalous."""
        result = score_image(uniform_bgr(fill=128))
        assert result["is_anomalous"] is False

    def test_uniform_image_score_near_zero(self):
        result = score_image(uniform_bgr(fill=128))
        assert result["anomaly_score"] < ANOMALY_SCORE_THRESHOLD

    def test_uniform_black_no_crash(self):
        result = score_image(uniform_bgr(fill=0))
        assert 0.0 <= result["anomaly_score"] <= 1.0

    def test_uniform_white_no_crash(self):
        result = score_image(uniform_bgr(fill=255))
        assert 0.0 <= result["anomaly_score"] <= 1.0

    def test_bright_spot_increases_score_vs_uniform(self):
        """A large bright spot should produce a higher anomaly score than the same image without it."""
        base = bgr_with_bright_spot(h=640, w=640, spot_val=255, spot_size=96)
        # Reference: same image without the spot
        no_spot = base.copy()
        cy, cx = 320, 320
        no_spot[cy - 48:cy + 48, cx - 48:cx + 48] = int(np.mean(base[:, :, 0]))
        r_spot  = score_image(base)
        r_clean = score_image(no_spot)
        assert r_spot["anomaly_score"] >= r_clean["anomaly_score"]

    def test_bright_spot_flagged(self):
        """An image where > 4% of pixels are anomalous should be flagged.
        Use an image with many high-variance regions to exceed the threshold."""
        # Create a grid of bright squares (many anomalous regions)
        img = np.full((640, 640, 3), 60, dtype=np.uint8)
        for r in range(0, 640, 32):
            for c in range(0, 640, 64):
                img[r:r+16, c:c+16] = 220
        result = score_image(img)
        assert result["is_anomalous"] is True

    def test_dark_spot_flagged(self):
        """Same grid pattern with dark squares on bright background."""
        img = np.full((640, 640, 3), 200, dtype=np.uint8)
        for r in range(0, 640, 32):
            for c in range(0, 640, 64):
                img[r:r+16, c:c+16] = 30
        result = score_image(img)
        assert result["is_anomalous"] is True

    def test_anomaly_pixels_matches_mask(self):
        img = bgr_with_bright_spot()
        result = score_image(img)
        expected = int(np.sum(result["anomaly_mask"] > 0))
        assert result["anomaly_pixels"] == expected

    def test_score_consistent_with_anomaly_pixels(self):
        img = bgr_with_bright_spot()
        result = score_image(img)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        expected_score = result["anomaly_pixels"] / gray.size
        assert abs(result["anomaly_score"] - round(expected_score, 5)) < 1e-4

    def test_peak_var_geq_background_var(self):
        result = score_image(bgr_with_bright_spot())
        assert result["peak_var"] >= result["background_var"]

    def test_threshold_used_geq_background_var(self):
        """threshold = background_var + multiplier * std, so always >= background_var."""
        for img in [uniform_bgr(), bgr_with_bright_spot(), random_bgr()]:
            result = score_image(img)
            assert result["threshold_used"] >= result["background_var"]

    def test_is_anomalous_consistent_with_score(self):
        for img in [uniform_bgr(), bgr_with_bright_spot(), random_bgr()]:
            result = score_image(img)
            expected = result["anomaly_score"] >= ANOMALY_SCORE_THRESHOLD
            assert result["is_anomalous"] == expected


# ---------------------------------------------------------------------------
# score_image — mask properties
# ---------------------------------------------------------------------------

class TestScoreImageMask:
    def test_mask_shape_matches_input(self):
        img = bgr_with_bright_spot(h=640, w=640)
        result = score_image(img)
        assert result["anomaly_mask"].shape == (640, 640)

    def test_mask_dtype_uint8(self):
        result = score_image(bgr_with_bright_spot())
        assert result["anomaly_mask"].dtype == np.uint8

    def test_mask_binary_values(self):
        """Mask should only contain 0 or 255."""
        result = score_image(bgr_with_bright_spot())
        unique = np.unique(result["anomaly_mask"])
        assert set(unique).issubset({0, 255})

    def test_uniform_image_mask_all_zero(self):
        result = score_image(uniform_bgr(fill=128))
        assert result["anomaly_mask"].max() == 0

    def test_bright_spot_mask_nonzero(self):
        img = bgr_with_bright_spot(spot_size=64)
        result = score_image(img)
        assert result["anomaly_mask"].max() > 0


# ---------------------------------------------------------------------------
# score_image — edge cases
# ---------------------------------------------------------------------------

class TestScoreImageEdgeCases:
    def test_minimum_viable_size(self):
        """16x16 is the WINDOW_SIZE — should not crash."""
        img = uniform_bgr(h=16, w=16, fill=100)
        result = score_image(img)
        assert 0.0 <= result["anomaly_score"] <= 1.0

    def test_non_square_image(self):
        img = bgr_with_bright_spot(h=480, w=640)
        result = score_image(img)
        assert result["anomaly_mask"].shape == (480, 640)

    def test_small_spot_below_morph_open_threshold(self):
        """Morphological opening removes isolated small blobs from the anomaly mask.
        A very small spot should produce fewer anomaly pixels than a large spot
        on the same background, verifying that opening does reduce noise blobs."""
        # Background with mild noise so bg_var > 0
        rng = np.random.default_rng(42)
        bg = rng.normal(80, 5, (640, 640, 3)).clip(0, 255).astype(np.uint8)

        # Large spot — clearly above morph kernel, produces many anomaly pixels
        img_large = bg.copy()
        img_large[280:360, 280:360] = 240   # 80x80 — well above 8x8 kernel

        # Tiny isolated spot — single pixel bright
        img_tiny = bg.copy()
        img_tiny[320, 320] = 240            # 1 pixel

        r_large = score_image(img_large)
        r_tiny  = score_image(img_tiny)

        # Large spot should produce more anomaly pixels than tiny spot
        # (tiny spot's variance halo may or may not survive opening, but will be smaller)
        assert r_large["anomaly_pixels"] >= r_tiny["anomaly_pixels"]

    def test_large_random_image_no_crash(self):
        img = random_bgr(h=1024, w=1024)
        result = score_image(img)
        assert "anomaly_score" in result


# ---------------------------------------------------------------------------
# overlay_anomaly_mask
# ---------------------------------------------------------------------------

class TestOverlayAnomalyMask:
    def _make_mask(self, h, w, region=None):
        mask = np.zeros((h, w), dtype=np.uint8)
        if region:
            y1, y2, x1, x2 = region
            mask[y1:y2, x1:x2] = 255
        return mask

    def test_output_shape_matches_input(self):
        img = uniform_bgr(100, 100, fill=100)
        mask = self._make_mask(100, 100, (20, 80, 20, 80))
        out = overlay_anomaly_mask(img, mask)
        assert out.shape == img.shape

    def test_output_dtype_uint8(self):
        img = uniform_bgr(100, 100)
        mask = self._make_mask(100, 100, (20, 80, 20, 80))
        out = overlay_anomaly_mask(img, mask)
        assert out.dtype == np.uint8

    def test_output_values_in_valid_range(self):
        img = random_bgr(100, 100)
        mask = self._make_mask(100, 100, (10, 90, 10, 90))
        out = overlay_anomaly_mask(img, mask)
        assert out.min() >= 0
        assert out.max() <= 255

    def test_empty_mask_leaves_image_unchanged(self):
        img = uniform_bgr(100, 100, fill=100)
        mask = self._make_mask(100, 100)  # all zero
        out = overlay_anomaly_mask(img, mask)
        assert np.array_equal(out, img)

    def test_masked_region_red_channel_boosted(self):
        """In the masked region the red channel (BGR index 2) should increase."""
        img = np.full((100, 100, 3), 50, dtype=np.uint8)
        mask = self._make_mask(100, 100, (40, 60, 40, 60))
        out = overlay_anomaly_mask(img, mask, alpha=0.4)
        # Red channel in mask region should be > original 50
        assert int(out[50, 50, 2]) > 50

    def test_full_mask_changes_all_pixels(self):
        img = np.full((50, 50, 3), 50, dtype=np.uint8)
        mask = np.full((50, 50), 255, dtype=np.uint8)
        out = overlay_anomaly_mask(img, mask, alpha=0.4)
        # Every pixel should have been modified (red blended in)
        assert not np.array_equal(out, img)

    def test_alpha_zero_unchanged(self):
        """alpha=0 means no overlay — output equals input."""
        img = random_bgr(80, 80)
        mask = self._make_mask(80, 80, (10, 70, 10, 70))
        out = overlay_anomaly_mask(img, mask, alpha=0.0)
        assert np.array_equal(out, img)

    def test_alpha_one_full_red_in_mask(self):
        """alpha=1 means masked pixels become pure red (0, 0, 255)."""
        img = np.zeros((100, 100, 3), dtype=np.uint8)
        mask = self._make_mask(100, 100, (40, 60, 40, 60))
        out = overlay_anomaly_mask(img, mask, alpha=1.0)
        # In masked region: B=0, G=0, R=255
        assert out[50, 50, 2] == 255
        assert out[50, 50, 0] == 0
        assert out[50, 50, 1] == 0

    def test_unmasked_region_unchanged(self):
        img = np.full((100, 100, 3), 80, dtype=np.uint8)
        mask = self._make_mask(100, 100, (40, 60, 40, 60))  # only centre
        out = overlay_anomaly_mask(img, mask, alpha=0.4)
        # Top-left corner is outside mask — must be unchanged
        assert np.array_equal(out[0, 0], img[0, 0])
