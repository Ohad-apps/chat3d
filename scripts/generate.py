#!/usr/bin/env python3
"""chat3d generation: issue -> Nemotron English prompt -> NVIDIA FLUX
reference image -> NVIDIA TRELLIS (image mode) GLB.

Runs inside GitHub Actions. Reads ISSUE_TITLE / ISSUE_BODY / NVIDIA_API_KEY
from the environment. Writes models/<slug>.glb + models/<slug>.jpg +
models/<slug>.json, updates models/registry.json, prints the slug.

TRELLIS hosted preview is image-mode only (official NVIDIA shell example
sends {"image": <base64>, ...}); text mode 504s. FLUX supplies the image.
TRELLIS only - no Forma fallback (Ohad, 2026-12-21).
"""
import base64
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
KEY = os.environ.get("NVIDIA_API_KEY", "")
CHAT_API = "https://integrate.api.nvidia.com/v1/chat/completions"
CHAT_MODEL = "nvidia/nemotron-3.5-super-vl-120b-a12b"
GENAI = "https://ai.api.nvidia.com/v1/genai"
TRELLIS_API = f"{GENAI}/microsoft/trellis"
# flux.1-dev/schnell hosted endpoints reached end-of-life 2026-12-06 (410).
FLUX_MODELS = ["black-forest-labs/flux.2-klein-4b", "qwen/qwen-image"]
NVCF_STATUS = "https://api.nvcf.nvidia.com/v2/nvcf/pexec/status"


def log(*a):
    print(*a, file=sys.stderr, flush=True)


def english_prompt(prompt, style):
    """Nemotron writes a short English object description for FLUX."""
    payload = {
        "model": CHAT_MODEL,
        "messages": [
            {"role": "system", "content":
             "You write prompts for an image model that will feed image-to-3D. "
             "Output ONLY one short English description of a single object, "
             "max 25 words, concrete materials/colors/shapes. No scene, no "
             "background, no people, no text. Example: 'small white "
             "lighthouse with red conical roof and windows, standing on a "
             "grey rock'."},
            {"role": "user", "content":
             f"Object: {prompt}\nStyle: {style or 'clean, minimal'}"},
        ],
        "temperature": 0.3,
        "max_tokens": 80,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    req = urllib.request.Request(
        CHAT_API, data=json.dumps(payload).encode(),
        headers={"Authorization": f"Bearer {KEY}",
                 "Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            data = json.loads(resp.read())
        text = data["choices"][0]["message"]["content"].strip()
        text = text.strip('"').splitlines()[0].strip()
        if text:
            return text[:200]
    except Exception as e:
        log(f"nemotron prompt failed ({e}), using raw prompt")
    return prompt[:200]


def nvcf_call(name, url, body, timeout=180):
    """POST to an NVCF genai endpoint, poll on 202. Returns body bytes."""
    req = urllib.request.Request(
        url, data=json.dumps(body).encode(), method="POST",
        headers={"Authorization": f"Bearer {KEY}",
                 "Content-Type": "application/json",
                 "Accept": "application/json",
                 "NVCF-POLL-SECONDS": "30"})
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            status, headers, data = resp.status, resp.headers, resp.read()
    except urllib.error.HTTPError as e:
        data = e.read()
        log(f"{name} submit HTTP {e.code} nvcf-status="
            f"{e.headers.get('nvcf-status')}: {data[:300]!r}")
        raise
    log(f"{name} submit HTTP {status}, {len(data)} bytes")
    if status == 200:
        return data
    req_id = headers.get("NVCF-REQID") or headers.get("nvcf-reqid")
    if not req_id:
        try:
            parsed = json.loads(data)
            req_id = parsed.get("reqId") or parsed.get("id")
        except Exception:
            pass
    if not req_id:
        raise RuntimeError(f"{name} {status} without NVCF-REQID: {data[:300]!r}")
    log(f"{name} polling NVCF request {req_id}")
    deadline = time.time() + timeout
    while time.time() < deadline:
        time.sleep(5)
        poll = urllib.request.Request(
            f"{NVCF_STATUS}/{req_id}",
            headers={"Authorization": f"Bearer {KEY}",
                     "Accept": "application/json",
                     "NVCF-POLL-SECONDS": "30"})
        try:
            with urllib.request.urlopen(poll, timeout=120) as resp:
                pstatus, pdata = resp.status, resp.read()
        except urllib.error.HTTPError as e:
            if e.code == 202:
                continue
            log(f"{name} poll HTTP {e.code} nvcf-status="
                f"{e.headers.get('nvcf-status')}: {e.read()[:300]!r}")
            raise
        log(f"{name} poll HTTP {pstatus}, {len(pdata)} bytes")
        if pstatus == 202:
            continue
        return pdata
    raise TimeoutError(f"{name} polling exceeded {timeout}s")


def extract_artifact(name, body):
    """Normalize genai response shapes to artifact bytes, or None."""
    if body[:4] == b"glTF" or body[:3] == b"\xff\xd8\xff" or body[:4] == b"\x89PNG":
        return body
    try:
        data = json.loads(body)
    except Exception:
        log(f"{name}: non-JSON body, first bytes {body[:60]!r}")
        return None
    log(f"{name} response keys={list(data)[:10]}")
    artifacts = data.get("artifacts") or data.get("output") or []
    if isinstance(artifacts, dict):
        artifacts = [artifacts[k] for k in sorted(artifacts)]
    if not artifacts:
        log(f"{name}: no artifacts, body[:300]={body[:300]!r}")
        return None
    art = artifacts[0]
    if isinstance(art, str):
        if art.startswith("http"):
            with urllib.request.urlopen(art, timeout=120) as resp:
                return resp.read()
        return base64.b64decode(art)
    if isinstance(art, dict):
        log(f"{name} artifact keys={list(art)[:10]}")
        for field in ("base64", "data"):
            if art.get(field):
                return base64.b64decode(art[field])
        if art.get("url"):
            with urllib.request.urlopen(art["url"], timeout=120) as resp:
                return resp.read()
    return None


def flux_image(prompt):
    """Reference image via NVIDIA FLUX. Tries dev, falls back to schnell."""
    image_prompt = (
        f"{prompt}, single object centered on a plain white background, "
        "full object visible, product photo, studio lighting, "
        "no text, no people, no shadow on background")
    log(f"flux prompt: {image_prompt}")
    last = None
    for model in FLUX_MODELS:
        if "klein" in model:
            # klein rejects steps>4, cfg>1, mode and seed fields.
            body = {"prompt": image_prompt, "cfg_scale": 1,
                    "width": 1024, "height": 1024, "steps": 4}
        else:
            body = {"prompt": image_prompt, "mode": "base", "cfg_scale": 3.5,
                    "width": 1024, "height": 1024, "seed": 0, "steps": 30}
        for attempt in (1, 2):
            try:
                data = nvcf_call(f"FLUX[{model}]", f"{GENAI}/{model}", body)
                img = extract_artifact("FLUX", data)
                if img and len(img) > 5_000:
                    log(f"FLUX image {len(img)} bytes via {model}")
                    return img
                raise RuntimeError("FLUX returned no usable image")
            except urllib.error.HTTPError as e:
                last = e
                if e.code in (400, 404, 410, 422):
                    break  # wrong model/body shape; try next variant
                log(f"FLUX attempt {attempt} failed: {e}")
                time.sleep(10)
            except Exception as e:
                last = e
                log(f"FLUX attempt {attempt} failed: {e}")
                time.sleep(10)
    raise last


def trellis_glb(image_bytes):
    """TRELLIS image mode, per NVIDIA's official shell example."""
    body = {
        "image": base64.b64encode(image_bytes).decode(),
        "slat_cfg_scale": 3,
        "ss_cfg_scale": 7.5,
        "slat_sampling_steps": 25,
        "ss_sampling_steps": 25,
        "seed": 0,
    }
    # NVCF TRELLIS workers 504-error while degraded/cold; spaced retries
    # give a warmed node a chance to pick the request up.
    last = None
    for attempt in (1, 2, 3, 4):
        try:
            data = nvcf_call("TRELLIS", TRELLIS_API, body, timeout=300)
            glb = extract_artifact("TRELLIS", data)
            if glb:
                return glb
            raise RuntimeError("TRELLIS returned no GLB artifact")
        except Exception as e:
            last = e
            log(f"TRELLIS attempt {attempt} failed: {e}")
            if attempt < 4:
                time.sleep(20 * attempt)
    raise last


def slugify(text, fallback):
    slug = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    return slug[:48] or fallback


def main():
    title = os.environ.get("ISSUE_TITLE", "")
    body = os.environ.get("ISSUE_BODY", "")
    prompt = title.removeprefix("[chat3d]").strip()
    style = ""
    for line in body.splitlines():
        line = line.strip()
        for prefix in ("prompt:", "תיאור:"):
            if line.startswith(prefix):
                prompt = line.removeprefix(prefix).strip() or prompt
        for prefix in ("style:", "סגנון:"):
            if line.startswith(prefix):
                style = line.removeprefix(prefix).strip()
    if not prompt:
        log("empty prompt")
        return 1
    if not KEY:
        log("NVIDIA_API_KEY missing")
        return 1

    t0 = time.time()
    eng = english_prompt(prompt, style)
    log(f"english prompt ({time.time() - t0:.1f}s): {eng}")

    t1 = time.time()
    image = flux_image(eng)
    log(f"FLUX done in {time.time() - t1:.1f}s, image {len(image)} bytes")

    t2 = time.time()
    glb = trellis_glb(image)
    log(f"TRELLIS done in {time.time() - t2:.1f}s, GLB {len(glb)} bytes")
    if glb[:4] != b"glTF" or len(glb) <= 10_000:
        log(f"invalid GLB: magic={glb[:4]!r} size={len(glb)}")
        return 1

    registry_path = ROOT / "models" / "registry.json"
    registry = json.loads(registry_path.read_text()) if registry_path.exists() else []
    base = slugify(eng, f"model-{len(registry) + 1}")
    slug, n = base, 2
    while any(m["slug"] == slug for m in registry):
        slug = f"{base}-{n}"
        n += 1
    (ROOT / "models" / f"{slug}.glb").write_bytes(glb)
    ext = "png" if image[:4] == b"\x89PNG" else "jpg"
    (ROOT / "models" / f"{slug}.{ext}").write_bytes(image)
    entry = {
        "slug": slug,
        "title": prompt[:60],
        "prompt": prompt,
        "style": style,
        "type": "glb",
        "file": f"models/{slug}.glb",
        "image": f"models/{slug}.{ext}",
        "trellis_prompt": eng,
        "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    (ROOT / "models" / f"{slug}.json").write_text(
        json.dumps(entry, ensure_ascii=False, indent=2) + "\n")
    registry.insert(0, entry)
    registry_path.write_text(json.dumps(registry, ensure_ascii=False, indent=2) + "\n")
    log(f"total {time.time() - t0:.1f}s")
    print(slug)
    return 0


if __name__ == "__main__":
    sys.exit(main())
