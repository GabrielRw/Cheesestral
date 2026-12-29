"""Optional Pixtral 12B visual rind and aging log inspector with offline CV audit."""

from __future__ import annotations

import base64
import json
import mimetypes
import os
import re
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

import httpx
import numpy as np
from PIL import Image

from cheesestral.schemas import RindAuditRecord

REPO_ROOT = Path(__file__).resolve().parents[3]
SAMPLE_RIND_DIR = REPO_ROOT / "data" / "sample" / "rind_photos"

CameraMode = Literal["sentinel_camera", "phone_flip", "robot_arm"]
ProviderMode = Literal["auto", "local_openai", "mistral_api", "offline_cv"]
ResolvedProvider = Literal["local_openai", "mistral_api", "offline_cv"]

CAMERA_MODES: dict[str, str] = {
    "sentinel_camera": "Fixed IP67 moisture proof sentinel camera inside the cave",
    "phone_flip": "Handheld smartphone snapshot captured during scheduled wheel flipping",
    "robot_arm": "Automated aging robot arm camera capturing repeatable wheel positions",
}

RIND_DISCLAIMER = (
    "Notice: Public mold proxies and automated surface change scores assist routine "
    "affinage logging and staff training only. They do not replace production affinage "
    "grading distinguishing desirable molds (Penicillium candidum, Geotrichum) from wild "
    "cave contaminants (Mucor, black spot)."
)

CRIDB_ATTRIBUTION = (
    "Real cheese wheel sample photos sourced from CR-IDB (The Cheese Ripeness Image Data Base, "
    "University of Cagliari and Podda Granarolo dairy, Figshare DOI 10.6084/m9.figshare.25756239.v1, "
    "licensed under CC BY 4.0)."
)

DEFAULT_LOCAL_MODEL = "mistralai/Pixtral-12B-2409"
DEFAULT_MISTRAL_API_URL = "https://api.mistral.ai/v1/chat/completions"
DEFAULT_MISTRAL_MODEL = "pixtral-12b-2409"


def _strip_prose_dashes(text: str) -> str:
    """Ensure user facing summaries and findings contain no hyphens or dashes."""
    cleaned = text.replace("\u2014", ", ").replace("\u2013", " to ")
    cleaned = re.sub(r"(?<=[A-Za-z])-(?=[A-Za-z])", " ", cleaned)
    cleaned = cleaned.replace(" - ", ", ")
    return " ".join(cleaned.split())


def get_real_cridb_rind_paths() -> tuple[Path, Path] | None:
    """Return paths to real CR-IDB Day 18 and Day 30 cheese wheel photos when downloaded.

    Source: CR-IDB (University of Cagliari, Figshare 10.6084/m9.figshare.25756239.v1, CC BY 4.0).
    """
    target_dir = SAMPLE_RIND_DIR
    try:
        from cheesestral.config import get_settings

        target_dir = Path(get_settings().rind_photos_dir)
    except Exception:
        pass
    day18 = target_dir / "cridb_day18_wheel.jpg"
    day30 = target_dir / "cridb_day30_wheel.jpg"
    if day18.is_file() and day30.is_file():
        return day18, day30
    return None


def get_sample_rind_paths() -> tuple[Path, Path]:
    """Return paths to the bundled procedural Day 1 and Day 21 sample rind photos."""
    target_dir = SAMPLE_RIND_DIR
    try:
        from cheesestral.config import get_settings

        target_dir = Path(get_settings().rind_photos_dir)
    except Exception:
        pass
    day1 = target_dir / "day1_cream_wheel.png"
    day21 = target_dir / "day21_aged_wheel.png"
    if not day1.exists() or not day21.exists():
        generate_sample_rind_photos(target_dir)
    return day1, day21


def generate_sample_rind_photos(output_dir: Path | str | None = None) -> tuple[Path, Path]:
    """Generate realistic procedural Day 1 and Day 21 cheese wheel PNG photos."""
    dest = Path(output_dir) if output_dir is not None else SAMPLE_RIND_DIR
    dest.mkdir(parents=True, exist_ok=True)
    size = 512
    rng = np.random.default_rng(42)

    yy, xx = np.mgrid[0:size, 0:size]
    cx, cy = size / 2.0, size / 2.0
    dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
    radius = 198.0
    wheel_mask = dist <= radius
    # Smooth curved wheel shoulder factor instead of a sharp flat ring
    rim_t = np.clip((dist - (radius - 28.0)) / 28.0, 0.0, 1.0) ** 1.8

    # Natural spruce aging plank background with fine horizontal grain and plank seam
    grain = (
        np.sin(yy * 0.42 + np.sin(xx * 0.008) * 1.4) * 3.2
        + np.sin(yy * 1.15) * 1.4
        + rng.normal(0.0, 2.8, (size, size))
    )
    plank_seam = np.exp(-((yy - 168.0) ** 2) / 3.0) * 28.0 + np.exp(-((yy - 344.0) ** 2) / 3.0) * 28.0
    wood = np.stack(
        [
            np.clip(126 + grain - plank_seam, 0, 255),
            np.clip(98 + grain * 0.85 - plank_seam * 0.85, 0, 255),
            np.clip(70 + grain * 0.7 - plank_seam * 0.7, 0, 255),
        ],
        axis=-1,
    )
    # Soft contact shadow beneath the wheel
    shadow_dist = np.sqrt((xx - (cx + 10.0)) ** 2 + (yy - (cy + 14.0)) ** 2)
    shadow = np.where((shadow_dist <= radius + 24.0) & (~wheel_mask), np.clip(1.0 - (shadow_dist - radius) / 28.0, 0.0, 1.0), 0.0)
    wood = wood * (1.0 - 0.36 * shadow[..., None])

    # Shared directional lighting dome over wheel face
    nx = (xx - cx) / radius
    ny = (yy - cy) / radius
    light = np.clip(1.03 - 0.16 * (nx + 0.32) ** 2 - 0.16 * (ny + 0.32) ** 2, 0.76, 1.06)

    # Day 1 clean cream wheel with subtle cheesecloth weave
    fine_cloth = np.sin(xx * 0.85) * 1.2 + np.sin(yy * 0.85) * 1.2
    pores = rng.normal(0.0, 3.0, (size, size))
    day1_rind = np.stack(
        [
            238.0 * light + fine_cloth + pores,
            226.0 * light + fine_cloth * 0.9 + pores,
            188.0 * light + fine_cloth * 0.75 + pores,
        ],
        axis=-1,
    )
    day1_rim_mul = 1.0 - rim_t[..., None] * np.array([0.11, 0.15, 0.22])
    day1_rind *= day1_rim_mul
    day1_img = np.where(wheel_mask[..., None], np.clip(day1_rind, 0, 255), np.clip(wood, 0, 255)).astype(np.uint8)

    # Day 21 natural aged rind with warmer golden ochre shift, mottle, cracks, sheen, and dark spot cluster
    mottle_low = (
        np.sin(xx * 0.055 + 0.8) * np.cos(yy * 0.05 - 0.3) * 11.0
        + np.sin((xx + yy) * 0.032) * 7.5
        + np.cos((xx - yy) * 0.08) * 5.0
    )
    age_noise = rng.normal(0.0, 6.4, (size, size))
    day21_rind = np.stack(
        [
            212.0 * light + mottle_low + age_noise + fine_cloth * 0.5,
            185.0 * light + mottle_low * 0.88 + age_noise * 0.95 + fine_cloth * 0.4,
            128.0 * light + mottle_low * 0.62 + age_noise * 0.82 + fine_cloth * 0.3,
        ],
        axis=-1,
    )
    day21_rim_mul = 1.0 - rim_t[..., None] * np.array([0.22, 0.28, 0.36])
    day21_rind *= day21_rim_mul

    # Subtle organic drying fissures blended into the rind
    crack_strength = np.zeros((size, size), dtype=np.float32)
    for start_x, start_y, dx, dy, steps in [
        (190, 240, 1.05, 0.25, 65),
        (225, 295, 0.95, -0.32, 54),
        (292, 265, 0.58, 0.72, 48),
    ]:
        px, py = float(start_x), float(start_y)
        angle = 0.0
        for step in range(steps):
            fade = np.sin(np.pi * step / max(1, steps - 1))
            ix, iy = int(round(px)), int(round(py))
            if 2 <= ix < size - 2 and 2 <= iy < size - 2:
                crack_strength[iy, ix] = max(crack_strength[iy, ix], 0.38 * fade)
                crack_strength[iy - 1 : iy + 2, ix - 1 : ix + 2] = np.maximum(
                    crack_strength[iy - 1 : iy + 2, ix - 1 : ix + 2],
                    0.18 * fade,
                )
            angle += float(rng.normal(0.0, 0.28))
            px += dx * 0.85 + float(np.sin(angle) * 0.6)
            py += dy * 0.85 + float(np.cos(angle) * 0.6)
    crack_strength *= wheel_mask
    day21_rind *= (1.0 - crack_strength[..., None] * np.array([0.85, 0.90, 0.95]))

    # Subtle moisture sheen highlight patch near upper left illumination dome
    sheen_dist = np.sqrt((xx - (cx - 64.0)) ** 2 + (yy - (cy - 54.0)) ** 2)
    sheen_strength = np.clip(1.0 - sheen_dist / 64.0, 0.0, 1.0) ** 2
    day21_rind = day21_rind + sheen_strength[..., None] * np.array([42.0, 46.0, 54.0])

    # Distinct dark spot test cluster in upper right quadrant (clearly detectable by offline CV)
    spot_specs = [
        (cx + 76, cy - 58, 22.0, 0.88),
        (cx + 104, cy - 42, 16.0, 0.84),
        (cx + 54, cy - 36, 13.0, 0.80),
        (cx + 88, cy - 82, 11.0, 0.78),
        (cx + 72, cy - 34, 9.5, 0.74),
    ]
    spot_field = np.zeros((size, size), dtype=np.float32)
    for sx, sy, sr, strength in spot_specs:
        d = np.sqrt((xx - sx) ** 2 + (yy - sy) ** 2)
        blob = np.clip(1.0 - d / sr, 0.0, 1.0) ** 0.9 * strength
        spot_field = np.maximum(spot_field, blob)
    spot_texture = np.clip(0.92 + rng.normal(0.0, 0.14, (size, size)), 0.55, 1.05)
    dark_factor = 1.0 - np.clip(spot_field * spot_texture, 0.0, 0.86)
    day21_rind *= dark_factor[..., None]

    # Soft desirable white bloom dusting near lower left area
    bloom_field = np.clip(1.0 - np.sqrt((xx - (cx - 90)) ** 2 + (yy - (cy + 34)) ** 2) / 62.0, 0.0, 1.0)
    bloom_specks = (rng.random((size, size)) < bloom_field * 0.25) & wheel_mask
    day21_rind[bloom_specks] = np.clip(day21_rind[bloom_specks] + np.array([28.0, 29.0, 26.0]), 0, 255)

    day21_img = np.where(wheel_mask[..., None], np.clip(day21_rind, 0, 255), np.clip(wood, 0, 255)).astype(np.uint8)

    day1_path = dest / "day1_cream_wheel.png"
    day21_path = dest / "day21_aged_wheel.png"
    Image.fromarray(day1_img, mode="RGB").save(day1_path, format="PNG")
    Image.fromarray(day21_img, mode="RGB").save(day21_path, format="PNG")
    return day1_path, day21_path


def resolve_provider(provider: str = "auto") -> ResolvedProvider:
    """Resolve the active visual inspection provider."""
    normalized = (provider or "auto").strip().lower()
    if normalized in ("local_openai", "mistral_api", "offline_cv"):
        return normalized  # type: ignore[return-value]
    if normalized != "auto":
        raise ValueError(f"Unsupported vision provider: {provider}")

    local_url = os.environ.get("CHEESESTRAL_PIXTRAL_BASE_URL", "").strip()
    if local_url:
        return "local_openai"
    mistral_key = os.environ.get("MISTRAL_API_KEY", "").strip()
    if mistral_key:
        return "mistral_api"
    return "offline_cv"


def _load_rgb_array(path: Path | str, target_size: tuple[int, int] = (256, 256)) -> np.ndarray:
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"Rind image not found: {file_path}")
    with Image.open(file_path) as im:
        rgb = im.convert("RGB").resize(target_size, resample=Image.Resampling.BILINEAR)
        return np.asarray(rgb, dtype=np.float32)


def _wheel_interior_mask(arr: np.ndarray) -> np.ndarray:
    """Focus metrics on the centered cheese wheel interior avoiding wooden shelf borders."""
    h, w, _ = arr.shape
    yy, xx = np.mgrid[0:h, 0:w]
    cy, cx = h / 2.0, w / 2.0
    radius = min(h, w) * 0.34
    return ((xx - cx) ** 2 + (yy - cy) ** 2) <= radius ** 2


def _image_metrics(arr: np.ndarray, mask: np.ndarray) -> dict[str, float]:
    """Compute color, dark spot, edge roughness, and moisture sheen indicators."""
    pixels = arr[mask]
    mean_rgb = pixels.mean(axis=0)

    lum = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
    max_c = arr.max(axis=2)
    min_c = arr.min(axis=2)
    sat = np.divide(max_c - min_c, max_c, out=np.zeros_like(max_c), where=max_c > 1e-3)

    # Dark spot coverage relative to wheel median luminance to stay robust under photo exposure changes
    median_lum = float(np.median(lum[mask]))
    dark_thresh = min(115.0, median_lum * 0.58)
    dark_mask = (lum < dark_thresh) & mask
    dark_spot_pct = float(dark_mask.sum() / max(1, mask.sum()) * 100.0)

    # Simple Sobel style finite difference edge energy
    gx = np.abs(np.diff(lum, axis=1, prepend=lum[:, :1]))
    gy = np.abs(np.diff(lum, axis=0, prepend=lum[:1, :]))
    edge_mag = np.sqrt(gx ** 2 + gy ** 2)
    edge_mean = float(edge_mag[mask].mean())

    # Specular moisture sheen proxy (pixels notably brighter than wheel median with low saturation)
    mean_lum = float(lum[mask].mean())
    sheen_thresh = max(210.0, min(246.0, mean_lum + 36.0))
    sheen_mask = (lum > sheen_thresh) & (sat < 0.26) & mask
    sheen_pct = float(sheen_mask.sum() / max(1, mask.sum()) * 100.0)

    return {
        "mean_r": float(mean_rgb[0]),
        "mean_g": float(mean_rgb[1]),
        "mean_b": float(mean_rgb[2]),
        "mean_luminance": float(lum[mask].mean()),
        "dark_spot_coverage_pct": dark_spot_pct,
        "edge_energy": edge_mean,
        "moisture_sheen_pct": sheen_pct,
    }


def analyze_rind_offline_cv(
    image_after_path: Path | str,
    image_before_path: Path | str | None = None,
    camera_mode: CameraMode = "phone_flip",
    day_start: int = 1,
    day_current: int = 21,
) -> dict:
    """Run local Pillow and NumPy visual aging comparison without network calls."""
    after_arr = _load_rgb_array(image_after_path)
    mask = _wheel_interior_mask(after_arr)
    after_m = _image_metrics(after_arr, mask)

    if image_before_path is not None:
        before_arr = _load_rgb_array(image_before_path)
        before_m = _image_metrics(before_arr, mask)
        color_shift_rgb = float(
            np.sqrt(
                (after_m["mean_r"] - before_m["mean_r"]) ** 2
                + (after_m["mean_g"] - before_m["mean_g"]) ** 2
                + (after_m["mean_b"] - before_m["mean_b"]) ** 2
            )
        )
        color_shift_score = min(100.0, color_shift_rgb / 4.4167 * 2.2)
        dark_spot_delta = after_m["dark_spot_coverage_pct"] - before_m["dark_spot_coverage_pct"]
        edge_delta = after_m["edge_energy"] - before_m["edge_energy"]
        sheen_delta = after_m["moisture_sheen_pct"] - before_m["moisture_sheen_pct"]
        comparison_mode = "paired_comparison"
    else:
        before_m = None
        color_shift_rgb = 0.0
        color_shift_score = 0.0
        dark_spot_delta = after_m["dark_spot_coverage_pct"]
        edge_delta = max(0.0, after_m["edge_energy"] - 5.0)
        sheen_delta = after_m["moisture_sheen_pct"]
        comparison_mode = "single_snapshot"

    # Weighted composite surface change index (0 to 100)
    composite = (
        0.42 * color_shift_score
        + 0.30 * min(100.0, max(0.0, dark_spot_delta) * 18.0)
        + 0.16 * min(100.0, abs(edge_delta) * 10.0)
        + 0.12 * min(100.0, abs(sheen_delta) * 4.0)
    )
    surface_change_score = round(float(np.clip(composite, 0.0, 100.0)), 2)

    findings: list[str] = []
    if comparison_mode == "paired_comparison":
        findings.append(
            f"Mean rind color shifted by {color_shift_rgb:.1f} RGB units between Day {day_start} and Day {day_current}."
        )
    if after_m["dark_spot_coverage_pct"] >= 0.8 or dark_spot_delta >= 0.5:
        findings.append(
            f"Dark spot coverage reached {after_m['dark_spot_coverage_pct']:.2f}% (change of {dark_spot_delta:+.2f} percentage points). Manual inspection recommended."
        )
    else:
        findings.append(
            f"Dark spot coverage remains low at {after_m['dark_spot_coverage_pct']:.2f}% across the wheel interior."
        )
    if abs(edge_delta) >= 0.8:
        direction = "increased" if edge_delta > 0 else "softened"
        findings.append(
            f"Surface texture and crack edge signal {direction} by {abs(edge_delta):.2f} gradient units."
        )
    else:
        findings.append("Surface texture edge signal stayed stable between snapshots.")
    if abs(sheen_delta) >= 0.5:
        trend = "rose" if sheen_delta > 0 else "decreased"
        findings.append(
            f"Bright moisture sheen ratio {trend} by {abs(sheen_delta):.2f} percentage points."
        )

    summary = (
        f"Offline visual rind audit via {camera_mode.replace('_', ' ')} from Day {day_start} to Day {day_current} "
        f"recorded a surface change score of {surface_change_score:.1f} out of 100."
    )

    metrics = {
        "comparison_mode": comparison_mode,
        "camera_description": CAMERA_MODES.get(camera_mode, camera_mode),
        "color_shift_rgb": round(color_shift_rgb, 2),
        "dark_spot_coverage_pct": round(after_m["dark_spot_coverage_pct"], 3),
        "dark_spot_delta_pct": round(dark_spot_delta, 3),
        "surface_crack_edge_delta": round(edge_delta, 3),
        "moisture_sheen_pct": round(after_m["moisture_sheen_pct"], 3),
        "moisture_sheen_delta_pct": round(sheen_delta, 3),
        "mean_rgb_after": [round(after_m["mean_r"], 1), round(after_m["mean_g"], 1), round(after_m["mean_b"], 1)],
    }
    if before_m is not None:
        metrics["mean_rgb_before"] = [
            round(before_m["mean_r"], 1),
            round(before_m["mean_g"], 1),
            round(before_m["mean_b"], 1),
        ]

    return {
        "summary": _strip_prose_dashes(summary),
        "surface_change_score": surface_change_score,
        "findings": [_strip_prose_dashes(item) for item in findings],
        "metrics": metrics,
    }


def _encode_image_data_url(path: Path | str) -> str:
    file_path = Path(path)
    mime, _ = mimetypes.guess_type(str(file_path))
    mime_type = mime or "image/png"
    b64 = base64.b64encode(file_path.read_bytes()).decode("ascii")
    return f"data:{mime_type};base64,{b64}"


def _build_pixtral_messages(
    image_after_path: Path | str,
    image_before_path: Path | str | None,
    camera_mode: CameraMode,
    day_start: int,
    day_current: int,
) -> list[dict]:
    prompt = (
        f"You are assisting a creamery affinage team reviewing wheel aging photos from Day {day_start} "
        f"to Day {day_current} captured via {CAMERA_MODES.get(camera_mode, camera_mode)}. "
        "Respond strictly as JSON with keys: summary (string), surface_change_score (number 0 to 100), "
        "findings (array of concise observation strings covering rind color shift, dark spot presence, "
        "surface cracks, and moisture sheen). Do not claim laboratory grade mold identification. "
        "Never use hyphens or dashes in your prose."
    )
    content: list[dict] = [{"type": "text", "text": prompt}]
    if image_before_path is not None:
        content.append({"type": "text", "text": f"Reference photo from Day {day_start}:"})
        content.append({"type": "image_url", "image_url": {"url": _encode_image_data_url(image_before_path)}})
    content.append({"type": "text", "text": f"Current photo from Day {day_current}:"})
    content.append({"type": "image_url", "image_url": {"url": _encode_image_data_url(image_after_path)}})
    return [{"role": "user", "content": content}]


def _parse_vlm_response(text: str, fallback: dict) -> tuple[str, float, list[str]]:
    raw = text.strip()
    if raw.startswith("```"):
        raw = re.sub(r"^```[a-zA-Z]*\s*", "", raw)
        raw = re.sub(r"\s*```$", "", raw)
    try:
        parsed = json.loads(raw)
        if isinstance(parsed, dict):
            summary = _strip_prose_dashes(str(parsed.get("summary") or fallback["summary"]))
            score_val = float(parsed.get("surface_change_score", fallback["surface_change_score"]))
            score = round(max(0.0, min(100.0, score_val)), 2)
            raw_findings = parsed.get("findings")
            if isinstance(raw_findings, list) and raw_findings:
                findings = [_strip_prose_dashes(str(item)) for item in raw_findings]
            else:
                findings = list(fallback["findings"])
            return summary, score, findings
    except Exception:
        pass
    cleaned = _strip_prose_dashes(raw)
    summary = cleaned[:400] if cleaned else fallback["summary"]
    return summary, float(fallback["surface_change_score"]), list(fallback["findings"])


def _call_openai_vision(
    endpoint_url: str,
    model_name: str,
    api_key: str | None,
    messages: list[dict],
    http_client: httpx.Client | None,
    timeout_seconds: float,
) -> str:
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    payload = {
        "model": model_name,
        "messages": messages,
        "temperature": 0.1,
        "max_tokens": 512,
    }

    if http_client is not None:
        resp = http_client.post(endpoint_url, headers=headers, json=payload, timeout=timeout_seconds)
        resp.raise_for_status()
        data = resp.json()
    else:
        with httpx.Client(timeout=timeout_seconds) as client:
            resp = client.post(endpoint_url, headers=headers, json=payload)
            resp.raise_for_status()
            data = resp.json()

    return data["choices"][0]["message"]["content"]


def inspect_rind(
    cave_id: str,
    batch_id: str,
    image_after_path: Path | str,
    image_before_path: Path | str | None = None,
    camera_mode: CameraMode = "phone_flip",
    day_start: int = 1,
    day_current: int = 21,
    provider: ProviderMode = "auto",
    http_client: httpx.Client | None = None,
    timeout_seconds: float = 30.0,
) -> RindAuditRecord:
    """Inspect a cheese wheel rind photo pair using Pixtral 12B or offline CV."""
    if camera_mode not in CAMERA_MODES:
        raise ValueError(f"Unsupported camera mode: {camera_mode}")

    after_str = str(Path(image_after_path))
    before_str = str(Path(image_before_path)) if image_before_path is not None else None

    cv_result = analyze_rind_offline_cv(
        image_after_path=after_str,
        image_before_path=before_str,
        camera_mode=camera_mode,
        day_start=day_start,
        day_current=day_current,
    )

    chosen: ResolvedProvider = resolve_provider(provider)
    summary = cv_result["summary"]
    score = float(cv_result["surface_change_score"])
    findings = list(cv_result["findings"])
    metrics = dict(cv_result["metrics"])
    if "cridb_" in Path(after_str).name.lower() or (before_str and "cridb_" in Path(before_str).name.lower()):
        metrics["source_attribution"] = CRIDB_ATTRIBUTION

    if chosen == "local_openai":
        base_url = os.environ.get("CHEESESTRAL_PIXTRAL_BASE_URL", "").strip().rstrip("/")
        if not base_url:
            raise RuntimeError("CHEESESTRAL_PIXTRAL_BASE_URL must be set for local_openai provider.")
        endpoint = base_url if base_url.endswith("/chat/completions") else f"{base_url}/chat/completions"
        model_name = (
            os.environ.get("CHEESESTRAL_PIXTRAL_MODEL_ID", "").strip()
            or os.environ.get("CHEESESTRAL_PIXTRAL_MODEL", "").strip()
            or DEFAULT_LOCAL_MODEL
        )
        api_key = os.environ.get("CHEESESTRAL_PIXTRAL_API_KEY", "").strip() or None
        messages = _build_pixtral_messages(after_str, before_str, camera_mode, day_start, day_current)
        try:
            content = _call_openai_vision(endpoint, model_name, api_key, messages, http_client, timeout_seconds)
            summary, score, findings = _parse_vlm_response(content, cv_result)
            metrics["vision_model"] = model_name
        except Exception as exc:
            if provider == "auto":
                chosen = "offline_cv"
                metrics["fallback_reason"] = _strip_prose_dashes(f"Local Pixtral endpoint unavailable: {exc}")
            else:
                raise

    elif chosen == "mistral_api":
        api_key = os.environ.get("MISTRAL_API_KEY", "").strip()
        if not api_key:
            raise RuntimeError("MISTRAL_API_KEY must be set for mistral_api provider.")
        model_name = (
            os.environ.get("CHEESESTRAL_PIXTRAL_MODEL_ID", "").strip()
            or os.environ.get("CHEESESTRAL_PIXTRAL_MODEL", "").strip()
            or DEFAULT_MISTRAL_MODEL
        )
        messages = _build_pixtral_messages(after_str, before_str, camera_mode, day_start, day_current)
        try:
            content = _call_openai_vision(DEFAULT_MISTRAL_API_URL, model_name, api_key, messages, http_client, timeout_seconds)
            summary, score, findings = _parse_vlm_response(content, cv_result)
            metrics["vision_model"] = model_name
        except Exception as exc:
            if provider == "auto":
                chosen = "offline_cv"
                metrics["fallback_reason"] = _strip_prose_dashes(f"Mistral API unavailable: {exc}")
            else:
                raise

    return RindAuditRecord(
        id=f"rind_{uuid.uuid4().hex[:12]}",
        batch_id=batch_id,
        cave_id=cave_id,
        created_at=datetime.now(timezone.utc),
        camera_mode=camera_mode,
        provider_used=chosen,
        day_start=int(day_start),
        day_current=int(day_current),
        image_before_path=before_str,
        image_after_path=after_str,
        summary=summary,
        surface_change_score=score,
        findings=findings,
        disclaimer=RIND_DISCLAIMER,
        metrics=metrics,
    )
