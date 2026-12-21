#!/usr/bin/env python3
"""chat3d generation: issue -> Nemotron English prompt -> NVIDIA TRELLIS GLB.

Runs inside GitHub Actions. Reads ISSUE_TITLE / ISSUE_BODY / NVIDIA_API_KEY
from the environment. Writes models/<slug>.glb + models/<slug>.json, updates
models/registry.json, prints the slug for the workflow.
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
TRELLIS_API = "https://ai.api.nvidia.com/v1/genai/microsoft/trellis"
NVCF_STATUS = "https://api.nvcf.nvidia.com/v2/nvcf/pexec/status"


def log(*a):
    print(*a, file=sys.stderr, flush=True)


def english_prompt(prompt, style):
    """Nemotron compresses to a <=70-char English TRELLIS prompt."""
    payload = {
        "model": CHAT_MODEL,
        "messages": [
            {"role": "system", "content":
             "You write prompts for a text-to-3D model. Output ONLY one short "
             "English noun phrase describing a single object, max 60 "
             "characters, concrete materials/colors/shapes, no scene, no "
             "background, no people. Example: 'small white lighthouse with "
             "red conical roof on a rock'."},
            {"role": "user", "content":
             f"Object: {prompt}\nStyle: {style or 'clean, minimal'}"},
        ],
        "temperature": 0.3,
        "max_tokens": 60,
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
            return text[:70]
    except Exception as e:
        log(f"nemotron prompt failed ({e}), using raw prompt")
    return prompt[:70]


def extract_glb(status, headers, body):
    """Normalize TRELLIS response shapes to GLB bytes, or None."""
    if body[:4] == b"glTF":
        return body
    try:
        data = json.loads(body)
    except Exception:
        return None
    artifacts = data.get("artifacts") or data.get("output") or []
    if isinstance(artifacts, dict):
        artifacts = [artifacts[k] for k in sorted(artifacts)]
    if not artifacts:
        log(f"no artifacts; keys={list(data)[:10]} body[:500]={body[:500]!r}")
        return None
    art = artifacts[0]
    if isinstance(art, str):
        if art.startswith("http"):
            return fetch_url(art)
        return base64.b64decode(art)
    if isinstance(art, dict):
        for field in ("base64", "data"):
            if art.get(field):
                return base64.b64decode(art[field])
        if art.get("url"):
            return fetch_url(art["url"])
        log(f"unknown artifact shape; keys={list(art)[:10]}")
    return None


def fetch_url(url):
    with urllib.request.urlopen(url, timeout=120) as resp:
        return resp.read()


def trellis_once(prompt):
    """One TRELLIS generation. Returns GLB bytes; raises on failure."""
    body = {
        "mode": "text",
        "prompt": prompt,
        "ss_sampling_steps": 15,
        "slat_sampling_steps": 15,
        "output_format": "glb",
    }
    req = urllib.request.Request(
        TRELLIS_API, data=json.dumps(body).encode(), method="POST",
        headers={"Authorization": f"Bearer {KEY}",
                 "Content-Type": "application/json",
                 "Accept": "application/json",
                 "NVCF-POLL-SECONDS": "5"})
    try:
        with urllib.request.urlopen(req, timeout=90) as resp:
            status, headers, data = resp.status, resp.headers, resp.read()
    except urllib.error.HTTPError as e:
        data = e.read()
        log(f"TRELLIS submit HTTP {e.code} nvcf-status={e.headers.get(chr(110)+'vcf-status')} reqid={e.headers.get('NVCF-REQID')}: {data[:500]!r}")
        raise
    log(f"TRELLIS submit HTTP {status}, {len(data)} bytes")
    if status == 200:
        glb = extract_glb(status, headers, data)
        if glb:
            return glb
        raise RuntimeError("TRELLIS 200 but no GLB in body")
    req_id = headers.get("NVCF-REQID") or headers.get("nvcf-reqid")
    if not req_id:
        try:
            req_id = json.loads(data).get("reqId") or json.loads(data).get("id")
        except Exception:
            pass
    if not req_id:
        raise RuntimeError(f"TRELLIS {status} without NVCF-REQID: {data[:300]!r}")
    log(f"polling NVCF request {req_id}")
    deadline = time.time() + 180
    while time.time() < deadline:
        time.sleep(5)
        poll = urllib.request.Request(
            f"{NVCF_STATUS}/{req_id}",
            headers={"Authorization": f"Bearer {KEY}",
                     "Accept": "application/json",
                     "NVCF-POLL-SECONDS": "10"})
        try:
            with urllib.request.urlopen(poll, timeout=90) as resp:
                pstatus, pheaders, pdata = resp.status, resp.headers, resp.read()
        except urllib.error.HTTPError as e:
            if e.code == 202:
                continue
            log(f"poll HTTP {e.code}: {e.read()[:300]!r}")
            raise
        log(f"poll HTTP {pstatus}, {len(pdata)} bytes")
        if pstatus == 202:
            continue
        glb = extract_glb(pstatus, pheaders, pdata)
        if glb:
            return glb
        raise RuntimeError("TRELLIS poll done but no GLB in body")
    raise TimeoutError("TRELLIS polling exceeded 3 minutes")


def generate_glb(prompt):
    # NVCF gateway 504s on cold/degraded workers; spaced retries land on a
    # warmed node (documented behavior of the hosted TRELLIS preview).
    last = None
    for attempt in range(1, 5):
        try:
            return trellis_once(prompt)
        except Exception as e:
            last = e
            log(f"TRELLIS attempt {attempt} failed: {e}")
            if attempt < 4:
                time.sleep(15 * attempt)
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

    trellis_prompt = english_prompt(prompt, style)
    if "studio" not in trellis_prompt.lower() and len(trellis_prompt) <= 60:
        trellis_prompt = trellis_prompt + ", studio lighting"
    log(f"trellis prompt ({len(trellis_prompt)} chars): {trellis_prompt}")

    t0 = time.time()
    glb = generate_glb(trellis_prompt[:77])
    log(f"TRELLIS done in {time.time() - t0:.1f}s, GLB {len(glb)} bytes")
    if glb[:4] != b"glTF" or len(glb) <= 10_000:
        log(f"invalid GLB: magic={glb[:4]!r} size={len(glb)}")
        return 1

    registry_path = ROOT / "models" / "registry.json"
    registry = json.loads(registry_path.read_text()) if registry_path.exists() else []
    base = slugify(trellis_prompt, f"model-{len(registry) + 1}")
    slug, n = base, 2
    while any(m["slug"] == slug for m in registry):
        slug = f"{base}-{n}"
        n += 1
    (ROOT / "models" / f"{slug}.glb").write_bytes(glb)
    entry = {
        "slug": slug,
        "title": prompt[:60],
        "prompt": prompt,
        "style": style,
        "type": "glb",
        "file": f"models/{slug}.glb",
        "trellis_prompt": trellis_prompt,
        "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    (ROOT / "models" / f"{slug}.json").write_text(
        json.dumps(entry, ensure_ascii=False, indent=2) + "\n")
    registry.insert(0, entry)
    registry_path.write_text(json.dumps(registry, ensure_ascii=False, indent=2) + "\n")
    print(slug)
    return 0


if __name__ == "__main__":
    sys.exit(main())
