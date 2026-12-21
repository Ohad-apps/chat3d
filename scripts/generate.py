#!/usr/bin/env python3
"""chat3d generation: issue -> Kimi writes a Forma-Pipe script ->
3 visual review rounds (render PNG -> Kimi critic -> Kimi improves) ->
best script saved to the gallery.

Runs inside GitHub Actions. Reads ISSUE_TITLE / ISSUE_BODY / NVIDIA_API_KEY
from the environment. Writes models/<slug>.json, updates
models/registry.json, prints the slug.

Writer + critic: moonshotai/kimi-k3.1-pro on NVIDIA NIM (vision-language,
same org secret). TRELLIS is 504-down on NVIDIA, so generation is
Forma-Pipe scripts again, but Kimi can actually see the renders
(Nemotron VL critic was 503-blind). Ohad, 2026-12-21.
"""
import base64
import io
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
KEY = os.environ.get("NVIDIA_API_KEY", "")
CHAT_API = "https://integrate.api.nvidia.com/v1/chat/completions"
MODEL = "moonshotai/kimi-k3.1-pro"
FORMA_BIN = ROOT / "node_modules" / ".bin" / "forma-3d"

EXAMPLES = """Example 1 (wooden chair):
seat = box(0.45,0.45,0.04) | move(0,0,0.45)
back = box(0.45,0.04,0.5) | move(0,-0.205,0.72)
leg = box(0.04,0.04,0.45)
result = seat | add(back) | add(leg, at=[(-0.19,-0.19,0.225),(0.19,-0.19,0.225),(-0.19,0.19,0.225),(0.19,0.19,0.225)])

Example 2 (table lamp with materials):
base = cyl(0.14,0.03,at=[0,0,0.015]) | mat("base",color=(0.25,0.25,0.3),metallic=0.6,roughness=0.35)
stem = cyl(0.015,0.45,at=[0,0,0.255]) | mat("stem",color=(0.25,0.25,0.3),metallic=0.6,roughness=0.35)
shade = cone(0.16,0.09,0.2,at=[0,0,0.58]) | mat("shade",color=(0.95,0.85,0.6),roughness=0.8)
bulb = sphere(0.035,at=[0,0,0.52]) | mat("bulb",color=(1,0.9,0.6),emissive=(1,0.85,0.5))
result = base | add(stem) | add(shade) | add(bulb)"""

RULES = """Rules (violating these makes an ugly/broken model):
- Output ONLY the Forma-Pipe script. No prose, no markdown fences.
- Z is up, units are meters, ground is z=0. The object rests on z=0
  (or on its base/rock, which rests on z=0).
- at=[x,y,z] is the CENTER of the part. Stacking: a part of height h
  resting on a surface at height H needs center z = H + h/2 - overlap.
  Use overlap 0.02-0.05 so parts physically intersect, never just touch.
- EVERY part must overlap/touch the part below or beside it. No floating
  pieces, no gaps. Check each part's z-range against its support.
- The LAST line must be: result = partA | add(partB) | add(partC) ...
  unioning every visible part. Only the last assigned part is rendered.
- Cutter parts for cut() must not be added to result.
- Include the object's defining features (a lighthouse: tapered tower,
  door, windows, gallery deck with railing, glass lantern room, conical
  roof; a chair: seat, back, 4 legs...). Aim for 6-14 parts.
- Give every part a mat(...) with a realistic color. Use emissive for
  lights/glass glow, transmission+alpha for glass, metallic for metal.
- Realistic proportions relative to the whole. Total height roughly
  0.3-4 m. Center the object at x=0,y=0.
- Prefer revolve/loft/extrude2d/tube for non-boxy shapes (rocks, vases,
  handles) instead of plain boxes."""


def log(*a):
    print(*a, file=sys.stderr, flush=True)


def kimi(messages, label):
    """One Kimi chat call, streamed (non-streaming hangs: no headers
    for 300s+ on this endpoint). Retry once on 429/5xx/timeout."""
    payload = {
        "model": MODEL,
        "messages": messages,
        "max_tokens": 16384,
        "seed": 0,
        "stream": True,
        "reasoning_effort": "low",
    }
    last = None
    for attempt in (1, 2):
        req = urllib.request.Request(
            CHAT_API, data=json.dumps(payload).encode(), method="POST",
            headers={"Authorization": f"Bearer {KEY}",
                     "Content-Type": "application/json",
                     "Accept": "text/event-stream"})
        t0 = time.time()
        try:
            chunks, usage = [], {}
            with urllib.request.urlopen(req, timeout=180) as resp:
                for raw in resp:
                    if time.time() - t0 > 420:
                        raise TimeoutError("kimi stream exceeded 420s")
                    line = raw.decode("utf-8", "replace").strip()
                    if not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if data == "[DONE]":
                        break
                    try:
                        event = json.loads(data)
                    except Exception:
                        continue
                    if event.get("usage"):
                        usage = event["usage"]
                    for choice in event.get("choices") or []:
                        delta = choice.get("delta") or {}
                        if delta.get("content"):
                            chunks.append(delta["content"])
            text = "".join(chunks)
            log(f"kimi[{label}] ok in {time.time() - t0:.1f}s "
                f"chars={len(text)} tokens "
                f"prompt={usage.get('prompt_tokens')} "
                f"completion={usage.get('completion_tokens')}")
            if not text.strip():
                raise RuntimeError("kimi returned empty content")
            return text
        except urllib.error.HTTPError as e:
            body = e.read()[:400]
            log(f"kimi[{label}] HTTP {e.code}: {body!r}")
            last = e
            if e.code not in (429, 500, 502, 503, 504) or attempt == 2:
                raise
            time.sleep(15)
        except Exception as e:
            log(f"kimi[{label}] failed after {time.time() - t0:.0f}s: {e}")
            last = e
            if attempt == 2:
                raise
            time.sleep(15)
    raise last


def forma_spec():
    try:
        out = subprocess.run([str(FORMA_BIN), "spec"], capture_output=True,
                             text=True, timeout=30)
        if out.returncode == 0 and out.stdout.strip():
            return out.stdout.strip()
    except Exception as e:
        log(f"forma spec failed: {e}")
    return ("Forma-Pipe (Z-up): name = expr | op. Prims box(sx,sy,sz) "
            "cyl(r,h) cone(r0,r1,h) sphere(r) torus(R,r) pipe(ro,ri,h) "
            "revolve([(r,z),...]) extrude2d([(x,y),...],z0,z1) "
            "tube([(x,y,z),...],r=). Kwargs at=[x,y,z] z0=Z rot=(rx,ry,rz). "
            "Ops add(b) cut(b) bevel(edges,w) shell(t) move(x,y,z) "
            "mat(name,color=(r,g,b),metallic=,roughness=,alpha=,"
            "emissive=(r,g,b),transmission=). Last assigned part exports.")


def writer_system(spec):
    return ("You are an expert 3D modeler writing Forma-Pipe scripts.\n\n"
            f"Language reference:\n{spec}\n\n{RULES}\n\n{EXAMPLES}")


def extract_script(text):
    text = text.strip()
    fence = re.search(r"```(?:\w+)?\n(.*?)```", text, re.S)
    if fence:
        text = fence.group(1).strip()
    # Drop any prose lines that cannot be Forma-Pipe.
    lines = []
    for line in text.splitlines():
        s = line.strip()
        if not s or s.startswith("#") or re.match(r"^[\w.]+\s*=", s) \
                or s.startswith("|") or re.match(r"^[\w.]+\(", s):
            lines.append(line)
    return "\n".join(lines).strip()


def forma_eval(script, render=False):
    """Validate script; optionally render iso PNG of the final part.

    Returns (ok, error, facts_dict, png_bytes_or_None).
    """
    with tempfile.TemporaryDirectory() as td:
        src = Path(td) / "model.forma"
        src.write_text(script)
        cmd = [str(FORMA_BIN), "eval", "--json"]
        png_path = Path(td) / "preview.png"
        if render:
            cmd += ["--render", str(png_path), "--view", "iso",
                    "--size", "640"]
        cmd.append(str(src))
        try:
            out = subprocess.run(cmd, capture_output=True, text=True,
                                 timeout=120)
        except Exception as e:
            return False, f"forma CLI failed: {e}", {}, None
        try:
            data = json.loads(out.stdout.strip().splitlines()[-1])
        except Exception:
            return False, (f"forma exit {out.returncode}: "
                           f"{(out.stdout + out.stderr)[:400]}"), {}, None
        if not data.get("ok"):
            return False, data.get("error", "unknown forma error"), {}, None
        parts = data.get("parts") or {}
        names = re.findall(r"^(\w+)\s*=", script, re.M)
        final = parts.get(names[-1]) if names else None
        facts = {}
        if final:
            facts = {
                "components": final.get("components"),
                "size": [round(v, 3) for v in final.get("size", [])],
                "bbox_min_z": round(final["bbox_min"][2], 3)
                if final.get("bbox_min") else None,
                "watertight": final.get("watertight"),
            }
        png = png_path.read_bytes() if render and png_path.exists() else None
        return True, "", facts, png


def ensure_valid(script, spec, label):
    """Validate; repair with Kimi up to 2 rounds. Returns script or None."""
    for attempt in range(3):
        ok, err, facts, _ = forma_eval(script)
        if ok:
            log(f"valid[{label}] facts={facts}")
            return script
        log(f"invalid[{label}] attempt {attempt}: {err}")
        if attempt == 2:
            return None
        fixed = kimi([
            {"role": "system", "content": writer_system(spec)},
            {"role": "user", "content":
             f"This Forma-Pipe script failed validation:\n\n{script}\n\n"
             f"Error: {err}\n\nReturn the full corrected script only."},
        ], f"repair-{label}-{attempt}")
        script = extract_script(fixed)
    return None


def critic(prompt, style, script, facts, png):
    """Kimi looks at the render. Returns (score, defects, improvements,
    saw_image). Falls back to geometry-only critique if image rejected."""
    ask = (
        f"The user asked for: {prompt}"
        + (f" (style: {style})" if style else "")
        + ".\nThis is a render of a 3D model built for that request. "
        "Judge it harshly like a product designer: does it clearly read as "
        "the requested object? Floating/disconnected parts? Wrong "
        "proportions? Missing defining features? Ugly colors or plain "
        "boxes where a shaped form belongs? Sunk into or hovering above "
        "its base?\n"
        f"Geometry facts: {json.dumps(facts)} "
        "(components>1 means disconnected floating shells - a serious "
        "defect).\n"
        "Reply with ONLY JSON: {\"score\": <1-10>, \"defects\": "
        "[\"...\"], \"improvements\": [\"concrete fix instructions with "
        "numbers where possible\"]}")
    attempts = []
    if png:
        attempts.append(("png", "image/png", png))
        try:
            from PIL import Image
            buf = io.BytesIO()
            Image.open(io.BytesIO(png)).convert("RGB").save(
                buf, "JPEG", quality=85)
            attempts.append(("jpeg", "image/jpeg", buf.getvalue()))
        except Exception as e:
            log(f"jpeg conversion unavailable: {e}")
    for kind, mime, blob in attempts:
        uri = f"data:{mime};base64," + base64.b64encode(blob).decode()
        try:
            text = kimi([{"role": "user", "content": [
                {"type": "text", "text": ask},
                {"type": "image_url", "image_url": {"url": uri}},
            ]}], f"critic-{kind}")
            return (*parse_critique(text), True)
        except Exception as e:
            log(f"critic image ({kind}) failed: {e}")
    log("critic falling back to geometry-only (no image)")
    text = kimi([{"role": "user", "content":
                  ask + f"\n\nThe Forma-Pipe script:\n{script}"}],
                "critic-text")
    return (*parse_critique(text), False)


def parse_critique(text):
    m = re.search(r"\{.*\}", text, re.S)
    if m:
        try:
            data = json.loads(m.group(0))
            score = float(data.get("score", 5))
            return (max(1.0, min(10.0, score)),
                    [str(d) for d in data.get("defects", [])],
                    [str(i) for i in data.get("improvements", [])])
        except Exception:
            pass
    log(f"critic reply unparseable: {text[:300]!r}")
    return 5.0, ["critic reply unparseable"], []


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
    if not prompt or not KEY:
        log("empty prompt or NVIDIA_API_KEY missing")
        return 1
    if not FORMA_BIN.exists():
        log(f"forma-3d not installed at {FORMA_BIN}")
        return 1

    t0 = time.time()
    spec = forma_spec()
    system = writer_system(spec)

    text = kimi([
        {"role": "system", "content": system},
        {"role": "user", "content":
         f"Model this object: {prompt}"
         + (f"\nStyle: {style}" if style else "")},
    ], "write")
    script = ensure_valid(extract_script(text), spec, "initial")
    if not script:
        log("initial script never validated")
        return 1

    # build -> check -> improve, 3 rounds (Ohad), then a final check so
    # the last version is scored too; keep the best-scoring script.
    scores, best_score, best_script = [], -1.0, script
    for rnd in range(1, 5):
        ok, err, facts, png = forma_eval(script, render=True)
        if not ok:
            log(f"round {rnd}: render eval failed: {err}")
            break
        score, defects, improvements, saw = critic(
            prompt, style, script, facts, png)
        scores.append(score)
        log(f"round {rnd}: score={score} saw_image={saw} "
            f"components={facts.get('components')} defects={defects}")
        if score > best_score:
            best_score, best_script = score, script
        if score >= 9 or rnd == 4:
            break
        text = kimi([
            {"role": "system", "content": system},
            {"role": "user", "content":
             f"Object: {prompt}" + (f" (style: {style})" if style else "")
             + f"\n\nCurrent script (scored {score}/10):\n{script}\n\n"
             f"Defects found by visual review:\n"
             + "\n".join(f"- {d}" for d in defects)
             + "\nImprovements requested:\n"
             + "\n".join(f"- {i}" for i in improvements)
             + f"\nGeometry facts: {json.dumps(facts)}"
             "\n\nReturn the full improved script only. Fix every defect, "
             "keep what already works, add missing defining details."},
        ], f"improve-{rnd}")
        improved = ensure_valid(extract_script(text), spec, f"round{rnd}")
        if not improved:
            log(f"round {rnd}: improved script invalid, keeping previous")
            break
        script = improved

    registry_path = ROOT / "models" / "registry.json"
    registry = json.loads(registry_path.read_text()) \
        if registry_path.exists() else []
    nums = [int(m.group(1)) for m in
            (re.match(r"model-(\d+)$", e["slug"]) for e in registry) if m]
    n = max(nums, default=0) + 1
    slug = f"model-{n}"
    while any(e["slug"] == slug for e in registry):
        n += 1
        slug = f"model-{n}"
    entry = {
        "slug": slug,
        "title": prompt[:60],
        "prompt": prompt,
        "style": style,
        "type": "forma",
        "script": best_script,
        "reviews": scores,
        "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    (ROOT / "models" / f"{slug}.json").write_text(
        json.dumps(entry, ensure_ascii=False, indent=2) + "\n")
    registry.insert(0, entry)
    registry_path.write_text(
        json.dumps(registry, ensure_ascii=False, indent=2) + "\n")
    log(f"done slug={slug} scores={scores} best={best_score} "
        f"total={time.time() - t0:.1f}s")
    print(slug)
    return 0


if __name__ == "__main__":
    sys.exit(main())
