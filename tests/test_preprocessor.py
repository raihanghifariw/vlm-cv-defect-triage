"""
Unit tests for modules/preprocessor.py

Covers:
- load_image() from bytes, ndarray, and bad input
- reduce_noise() output shape and dtype
- equalize_lighting() output shape and dtype
- auto_crop_aoi() with uniform image (fallback path) and high-contrast image (Otsu path)
- resize_for_vlm() letterbox output dimensions
- generate_edge_map() output shape and channels
- run_pipeline() key presence, output size, and disable-AOI path
"""

import sys
import os
import pytest
import cv2
import numpy as np

# Ensure modules/ is on the path regardless of where pytest is invoked
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "modules"))

from preprocessor import (
    load_image,
    reduce_noise,
    equalize_lighting,
    auto_crop_aoi,
    resize_for_vlm,
    generate_edge_map,
    run_pipeline,
    encode_to_base64,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def make_bgr(h=200, w=200, fill=128, dtype=np.uint8) -> np.ndarray:
    """Return a solid-colour BGR image."""
    return np.full((h, w, 3), fill, dtype=dtype)


def make_bgr_noise(h=200, w=200, seed=42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.integers(0, 256, (h, w, 3), dtype=np.uint8)


def make_jpeg_bytes(img: np.ndarray, quality: int = 90) -> bytes:
    _, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return bytes(buf)


def make_high_contrast(h=300, w=300) -> np.ndarray:
    """White rectangle on black background — Otsu will find a clear contour."""
    img = np.zeros((h, w, 3), dtype=np.uint8)
    img[60:240, 60:240] = 255
    return img


# ---------------------------------------------------------------------------
# load_image
# ---------------------------------------------------------------------------

class TestLoadImage:
    def test_from_ndarray_copies(self):
        src = make_bgr()
        out = load_image(src)
        assert isinstance(out, np.ndarray)
        assert out.shape == src.shape
        # must be a copy — mutating src should not affect out
        src[0, 0] = [0, 0, 0]
        assert not np.array_equal(out[0, 0], src[0, 0])

    def test_from_bytes(self):
        img = make_bgr(100, 100, fill=200)
        raw = make_jpeg_bytes(img)
        out = load_image(raw)
        assert out.shape[:2] == (100, 100)
        assert out.ndim == 3

    def test_from_bytearray(self):
        img = make_bgr(80, 80, fill=100)
        raw = bytearray(make_jpeg_bytes(img))
        out = load_image(raw)
        assert out.ndim == 3

    def test_corrupt_bytes_raise(self):
        with pytest.raises(ValueError, match="Failed to decode"):
            load_image(b"not-an-image")

    def test_unsupported_type_raise(self):
        with pytest.raises(TypeError):
            load_image(12345)

    def test_empty_bytes_raise(self):
        # OpenCV raises cv2.error (not ValueError) for empty bytes
        import cv2 as _cv2
        with pytest.raises((ValueError, _cv2.error)):
            load_image(b"")


# ---------------------------------------------------------------------------
# reduce_noise
# ---------------------------------------------------------------------------

class TestReduceNoise:
    def test_output_shape_preserved(self):
        img = make_bgr_noise()
        out = reduce_noise(img)
        assert out.shape == img.shape

    def test_output_dtype_preserved(self):
        img = make_bgr_noise()
        out = reduce_noise(img)
        assert out.dtype == np.uint8

    def test_blurring_reduces_variance(self):
        img = make_bgr_noise()
        out = reduce_noise(img, kernel=(9, 9))
        assert float(np.var(out)) < float(np.var(img))


# ---------------------------------------------------------------------------
# equalize_lighting
# ---------------------------------------------------------------------------

class TestEqualizeLighting:
    def test_output_shape_preserved(self):
        img = make_bgr_noise()
        out = equalize_lighting(img)
        assert out.shape == img.shape

    def test_output_dtype_uint8(self):
        img = make_bgr_noise()
        out = equalize_lighting(img)
        assert out.dtype == np.uint8

    def test_uniform_image_unchanged_shape(self):
        img = make_bgr(fill=100)
        out = equalize_lighting(img)
        assert out.shape == img.shape

    def test_output_is_3channel_bgr(self):
        img = make_bgr_noise()
        out = equalize_lighting(img)
        assert out.ndim == 3
        assert out.shape[2] == 3


# ---------------------------------------------------------------------------
# auto_crop_aoi
# ---------------------------------------------------------------------------

class TestAutoCropAOI:
    def test_returns_tuple_of_two(self):
        img = make_bgr()
        result = auto_crop_aoi(img)
        assert isinstance(result, tuple)
        assert len(result) == 2

    def test_cropped_is_ndarray(self):
        img = make_bgr()
        cropped, _ = auto_crop_aoi(img)
        assert isinstance(cropped, np.ndarray)

    def test_uniform_image_uses_fallback_still_returns_image(self):
        # Uniform image: Otsu will fail -> variance fallback
        img = make_bgr(200, 200, fill=128)
        cropped, bbox = auto_crop_aoi(img)
        assert cropped.ndim == 3
        assert cropped.size > 0

    def test_high_contrast_image_otsu_path(self):
        # High contrast rectangle: Otsu should find a valid contour
        img = make_high_contrast()
        cropped, bbox = auto_crop_aoi(img)
        assert cropped.ndim == 3
        assert bbox is not None
        x, y, w, h = bbox
        assert w > 0 and h > 0

    def test_bbox_is_none_or_tuple(self):
        img = make_bgr()
        _, bbox = auto_crop_aoi(img)
        assert bbox is None or isinstance(bbox, tuple)

    def test_cropped_smaller_or_equal_original(self):
        img = make_high_contrast(300, 300)
        cropped, _ = auto_crop_aoi(img)
        assert cropped.shape[0] <= img.shape[0]
        assert cropped.shape[1] <= img.shape[1]

    def test_tiny_image_does_not_crash(self):
        img = np.zeros((10, 10, 3), dtype=np.uint8)
        cropped, _ = auto_crop_aoi(img)
        assert cropped is not None


# ---------------------------------------------------------------------------
# resize_for_vlm
# ---------------------------------------------------------------------------

class TestResizeForVLM:
    def test_square_output(self):
        img = make_bgr(300, 400)
        out = resize_for_vlm(img, target=(640, 640))
        assert out.shape == (640, 640, 3)

    def test_output_dtype_uint8(self):
        img = make_bgr_noise(300, 300)
        out = resize_for_vlm(img)
        assert out.dtype == np.uint8

    def test_aspect_ratio_preserved_via_letterbox(self):
        # Wide image 200x400: content should be centred with black bars top/bottom
        img = make_bgr(200, 400, fill=255)
        out = resize_for_vlm(img, target=(640, 640))
        # Top-left corner should be black (letterbox padding)
        assert tuple(out[0, 0]) == (0, 0, 0)

    def test_already_target_size(self):
        img = make_bgr(640, 640, fill=100)
        out = resize_for_vlm(img, target=(640, 640))
        assert out.shape == (640, 640, 3)

    def test_custom_target(self):
        img = make_bgr(100, 100)
        out = resize_for_vlm(img, target=(224, 224))
        assert out.shape == (224, 224, 3)


# ---------------------------------------------------------------------------
# generate_edge_map
# ---------------------------------------------------------------------------

class TestGenerateEdgeMap:
    def test_output_shape_matches_input(self):
        img = make_bgr_noise(640, 640)
        edge = generate_edge_map(img)
        assert edge.shape == img.shape

    def test_output_is_3channel(self):
        img = make_bgr_noise()
        edge = generate_edge_map(img)
        assert edge.ndim == 3
        assert edge.shape[2] == 3

    def test_output_dtype_uint8(self):
        img = make_bgr_noise()
        edge = generate_edge_map(img)
        assert edge.dtype == np.uint8

    def test_uniform_image_produces_no_edges(self):
        # Perfectly uniform image should have no Canny edges
        img = make_bgr(200, 200, fill=128)
        edge = generate_edge_map(img)
        assert edge.max() == 0


# ---------------------------------------------------------------------------
# run_pipeline
# ---------------------------------------------------------------------------

class TestRunPipeline:
    REQUIRED_KEYS = {
        "original", "processed", "edge_map",
        "bbox_aoi", "shape_in", "shape_out", "processing_ms",
    }

    def test_required_keys_present(self):
        img = make_bgr_noise()
        result = run_pipeline(img)
        assert self.REQUIRED_KEYS.issubset(result.keys())

    def test_processed_is_target_size(self):
        img = make_bgr_noise(300, 300)
        result = run_pipeline(img, config={"target_size": (640, 640)})
        assert result["processed"].shape == (640, 640, 3)

    def test_shape_in_matches_input(self):
        img = make_bgr_noise(123, 456)
        result = run_pipeline(img)
        assert result["shape_in"] == (123, 456)

    def test_processing_ms_positive(self):
        img = make_bgr_noise()
        result = run_pipeline(img)
        assert result["processing_ms"] > 0

    def test_from_bytes_input(self):
        img = make_bgr_noise(200, 200)
        raw = make_jpeg_bytes(img)
        result = run_pipeline(raw)
        assert self.REQUIRED_KEYS.issubset(result.keys())

    def test_aoi_disabled_bbox_is_none(self):
        img = make_bgr_noise(200, 200)
        result = run_pipeline(img, config={"aoi_enabled": False})
        assert result["bbox_aoi"] is None

    def test_aoi_enabled_bbox_type(self):
        img = make_high_contrast(300, 300)
        result = run_pipeline(img, config={"aoi_enabled": True})
        # bbox is either a tuple or None (uniform fallback)
        assert result["bbox_aoi"] is None or isinstance(result["bbox_aoi"], tuple)

    def test_custom_target_size(self):
        img = make_bgr_noise(200, 200)
        result = run_pipeline(img, config={"target_size": (224, 224), "aoi_enabled": False})
        assert result["processed"].shape == (224, 224, 3)

    def test_edge_map_shape_matches_processed(self):
        img = make_bgr_noise()
        result = run_pipeline(img)
        assert result["edge_map"].shape == result["processed"].shape


# ---------------------------------------------------------------------------
# encode_to_base64
# ---------------------------------------------------------------------------

class TestEncodeToBase64:
    def test_returns_string(self):
        img = make_bgr_noise(100, 100)
        b64 = encode_to_base64(img)
        assert isinstance(b64, str)

    def test_decodable(self):
        import base64
        img = make_bgr_noise(100, 100)
        b64 = encode_to_base64(img)
        raw = base64.b64decode(b64)
        arr = np.frombuffer(raw, dtype=np.uint8)
        decoded = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        assert decoded is not None
        assert decoded.shape[0] == 100
