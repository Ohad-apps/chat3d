#!/usr/bin/env python3
"""chat3d generation: issue -> Nemotron Forma-Pipe script -> validated model JSON.

Runs inside GitHub Actions. Reads ISSUE_TITLE / ISSUE_BODY / NVIDIA_API_KEY
from the environment. Writes models/<slug>.json, updates models/registry.json,
and prints the slug + title for the workflow to comment back on the issue.
"""
import base64
import json
import os
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODEL = "nvidia/nemotron-3.5-super-vl-120b-a12b"
API = "https://integrate.api.nvidia.com/v1/chat/completions"

SPEC = """Forma-Pipe (Z-up, watertight, default m; scalars persist):
name = expr | op (multi-line |; _tmp local; del("name"); def f(a=1)=expr; [e for i in range(n)]; math +-*/ sqrt sin cos tan asin acos atan atan2 abs pi; last exports).
Prims (at=(x,y,z)|[...], z0=Z, rot=(rx,ry,rz)):
box(sx,sy,sz) cyl(r,h,segs=32,axis=z) cone(r0,r1,h) sphere(r) torus(R,r) pipe(ro,ri,h)
revolve([(r,z),...],segs=32) extrude2d([(x,y),...],z0,z1,holes=) loft([(z,[(x,y),...]),...],t=0) sheet([[(x,y,z),...],...],t=0.02,closed=false) gear(z,m=,h=,bore=)
arc_tube(center=,rx=,rz=,start=-90,end=90,r=) tube([(x,y,z),...],r=) thread(r0,r1,pitch,turns) text3d("T",height=,depth=)
Ops (| or op(m,...); add/cut take at=):
add(b,at=) cut(b,at=) intersect(b) mirror(x|y|z) array(n,step) radial(n,r=,axis=z) shell(t,open_top=true) subsurf(levels=1,crease=false)
bevel(edges,w,segs=1) [vertical|top_rim|bottom_rim|outer_rim|sharp|all] extrude(faces,d) inset(faces,amt,depth=0) [top|bottom|sides|all]
move(x,y,z) rot(rx,ry,rz) scale(sx,sy,sz) align(x|y|z,min|center|max,val) on(base) align_z0(z)
mat(name,color=(r,g,b[,a]),metallic=0,roughness=0.5,alpha=1,emissive=(r,g,b),transmission=0,double_sided=false) color(r,g,b[,a]) smooth(angle=35) flat()"""

SYSTEM = f"""You are a 3D modeler writing Forma-Pipe scripts.

{SPEC}

Hard rules:
- Output ONLY the script. No markdown fences, no explanations.
- Units are meters. The object stands on z=0, centered near x=0,y=0.
- Build parts as named variables, then finish with ONE combined part as the
  last assignment, e.g. `result = base | add(stem) | add(shade)`.
  Only the last part is exported, so every visible piece must be added into it.
- `+` is arithmetic only, never union. Union is `| add(part)` or
  `| add(part, at=[(x,y,z), ...])` for repeated copies.
- move/rot/scale take positional arguments only: move(x,y,z), never move(z=1).
- IMPORTANT: at=(x,y,z) and move(x,y,z) position the part's CENTER.
  A cyl(r,h,at=[0,0,2.6]) spans z 2.6-h/2 .. 2.6+h/2. To stack part B on
  part A: B_center_z = A_center_z + A_height/2 + B_height/2 - overlap(0.05).
  Write the arithmetic in your head for every stacked part.
- EVERY part must physically touch or overlap the part below/beside it.
  Compute z positions so pieces stack with overlap, never float with a gap.
  A roof sits ON the walls, a lamp head ON the stem, windows embedded IN
  the wall surface. Double-check each move() z against the height of what
  it rests on.
- Include the object's defining features (a lighthouse: tapered tower,
  gallery deck, lamp room with glass, conical roof, door, windows; a chair:
  seat, backrest, four legs). A bare primitive is a failure.
- Realistic proportions: compare part sizes to the whole before writing.
- Use color: apply mat(name,color=(r,g,b)) or color(r,g,b) per part BEFORE
  combining (e.g. white tower, red roof, dark rock), so the model is not
  one flat beige solid. At least 2-3 distinct colors.
- Ground/base when appropriate (rock, plinth, floor slab) at z=0.
- Keep it recognizable and clean: 8-30 lines. Prefer box/cyl/cone/sphere/torus
  with bevel for softened edges.
- Mechanical/architectural geometry only; no organic sculpting."""


def ask(messages, timeout=120):
    payload = {
        "model": MODEL,
        "messages": messages,
        "temperature": 0.4,
        "max_tokens": 2000,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    req = urllib.request.Request(
        API,
        data=json.dumps(payload).encode(),
        headers={
            "Authorization": f"Bearer {os.environ['NVIDIA_API_KEY']}",
            "Content-Type": "application/json",
        },
    )
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = json.loads(resp.read())
            break
        except urllib.error.HTTPError as e:
            if e.code in (502, 503, 504) and attempt < 2:
                print(f"NVIDIA {e.code}, retry {attempt + 1}", file=sys.stderr)
                time.sleep(10 * (attempt + 1))
                continue
            raise
    text = data["choices"][0]["message"]["content"].strip()
    text = re.sub(r"^```[a-z]*\n|```$", "", text).strip()
    return text


def validate(script):
    """Return (ok, error). Uses forma-3d via npx, installed by the workflow."""
    check = ROOT / ".chat3d-check.mjs"
    check.write_text(
        "import { evalPipe, exportMesh } from 'forma-3d';\n"
        "import fs from 'fs';\n"
        "const script = fs.readFileSync(process.argv[2], 'utf8');\n"
        "const obs = await evalPipe(script);\n"
        "if (!obs.ok) { console.error(JSON.stringify(obs.warnings)); process.exit(1); }\n"
        "const glb = await exportMesh(script, 'glb');\n"
        "if (!glb.length) process.exit(1);\n"
        "console.log('ok', glb.length);\n"
    )
    tmp = ROOT / ".chat3d-model.fpipe"
    tmp.write_text(script)
    try:
        proc = subprocess.run(
            ["node", str(check), str(tmp)],
            capture_output=True, text=True, timeout=120, cwd=ROOT,
        )
        return proc.returncode == 0, (proc.stderr or proc.stdout).strip()[-1500:]
    finally:
        check.unlink(missing_ok=True)
        tmp.unlink(missing_ok=True)


def render_png(script):
    """Render preview PNG bytes via forma-3d, or None on failure."""
    check = ROOT / ".chat3d-render.mjs"
    check.write_text(
        "import { renderPng } from 'forma-3d';\n"
        "import fs from 'fs';\n"
        "const script = fs.readFileSync(process.argv[2], 'utf8');\n"
        "const png = await renderPng(script);\n"
        "fs.writeFileSync(process.argv[3], Buffer.from(png));\n"
    )
    tmp = ROOT / ".chat3d-model.fpipe"
    out = ROOT / ".chat3d-preview.png"
    tmp.write_text(script)
    try:
        proc = subprocess.run(
            ["node", str(check), str(tmp), str(out)],
            capture_output=True, text=True, timeout=60, cwd=ROOT,
        )
        if proc.returncode == 0 and out.exists():
            return out.read_bytes()
        print(f"render failed: {(proc.stderr or proc.stdout)[-300:]}", file=sys.stderr)
        return None
    except Exception as e:
        print(f"render error: {e}", file=sys.stderr)
        return None
    finally:
        check.unlink(missing_ok=True)
        tmp.unlink(missing_ok=True)
        out.unlink(missing_ok=True)


def critique(png_bytes, prompt, style):
    """VL critic. Returns dict {score, defects, improvements} or None."""
    b64 = base64.b64encode(png_bytes).decode()
    text = (
        f'The user asked for a 3D model of: "{prompt}"'
        + (f', style: "{style}"' if style else "")
        + ". This render is the current result. Judge strictly: does it read "
        "instantly as that object? Any floating/disconnected parts or gaps? "
        "Proportions realistic? Defining features present? Colors used well? "
        'Reply ONLY JSON: {"score": <1-10>, "defects": ["..."], '
        '"improvements": ["concrete Forma-Pipe-level fixes"]}'
    )
    messages = [{"role": "user", "content": [
        {"type": "text", "text": text},
        {"type": "image_url",
         "image_url": {"url": f"data:image/png;base64,{b64}"}},
    ]}]
    for attempt in range(2):
        try:
            raw = ask(messages, timeout=120)
            m = re.search(r"\{.*\}", raw, re.S)
            data = json.loads(m.group(0)) if m else {}
            score = float(data.get("score", 0))
            return {"score": score,
                    "defects": data.get("defects", []),
                    "improvements": data.get("improvements", [])}
        except Exception as e:
            print(f"critic attempt {attempt + 1} failed: {e}", file=sys.stderr)
    return None


def geometry_facts(script):
    """Per-part bbox/components from evalPipe, as compact text, or ''."""
    check = ROOT / ".chat3d-facts.mjs"
    check.write_text(
        "import { evalPipe } from 'forma-3d';\n"
        "import fs from 'fs';\n"
        "const script = fs.readFileSync(process.argv[2], 'utf8');\n"
        "const obs = await evalPipe(script);\n"
        "const out = {};\n"
        "for (const [k, v] of Object.entries(obs.parts || {})) "
        "out[k] = {components: v.components, bbox_min: v.bbox_min, "
        "bbox_max: v.bbox_max, volume: v.volume};\n"
        "console.log(JSON.stringify(out));\n"
    )
    tmp = ROOT / ".chat3d-model.fpipe"
    tmp.write_text(script)
    try:
        proc = subprocess.run(["node", str(check), str(tmp)],
                              capture_output=True, text=True, timeout=60, cwd=ROOT)
        return proc.stdout.strip()[-3000:] if proc.returncode == 0 else ""
    except Exception:
        return ""
    finally:
        check.unlink(missing_ok=True)
        tmp.unlink(missing_ok=True)


def critique_text(script, prompt, style):
    """Fallback critic when VL image screening is down: script + geometry
    facts (components>1 means disconnected/floating pieces)."""
    facts = geometry_facts(script)
    text = (
        f'The user asked for a 3D model of: "{prompt}"'
        + (f', style: "{style}"' if style else "")
        + ".\n\nForma-Pipe script:\n" + script
        + "\n\nGeometry facts per part (components>1 in the final part = "
          "disconnected/floating pieces; compare bbox z ranges to find gaps "
          "between stacked parts):\n" + facts
        + "\n\nJudge strictly: does this read as the object? Floating or "
          "disconnected parts? Proportions? Defining features present? "
          "Colors used? "
          'Reply ONLY JSON: {"score": <1-10>, "defects": ["..."], '
          '"improvements": ["concrete Forma-Pipe-level fixes"]}'
    )
    try:
        raw = ask([{"role": "user", "content": text}], timeout=120)
        m = re.search(r"\{.*\}", raw, re.S)
        data = json.loads(m.group(0)) if m else {}
        return {"score": float(data.get("score", 0)),
                "defects": data.get("defects", []),
                "improvements": data.get("improvements", [])}
    except Exception as e:
        print(f"text critic failed: {e}", file=sys.stderr)
        return None


def improve(script, review, prompt, style):
    defects = "\n".join(f"- {d}" for d in review["defects"]) or "- (none listed)"
    fixes = "\n".join(f"- {d}" for d in review["improvements"]) or "- (none listed)"
    messages = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content":
            f'Object: {prompt}\nStyle: {style or "clean, minimal"}\n\n'
            f"Current script:\n{script}\n\n"
            f"A visual review scored it {review['score']}/10. Defects:\n{defects}\n"
            f"Suggested improvements:\n{fixes}\n\n"
            "Rewrite the FULL script fixing every defect: all parts must touch/"
            "overlap (no floating pieces, check z stacking), add the missing "
            "defining details, use 2-3 colors via mat()/color() per part. "
            "Output ONLY the improved script."},
    ]
    return ask(messages)


def review_loop(script, prompt, style):
    """3 rounds: render -> critique -> improve. Returns (script, scores)."""
    scores = []
    best_script, best_score = script, -1
    for rnd in range(1, 4):
        png = render_png(script)
        if png is None:
            print(f"review {rnd}: render unavailable, skipping", file=sys.stderr)
            break
        review = critique(png, prompt, style)
        if review is None:
            print(f"review {rnd}: VL critic unavailable, text critic fallback",
                  file=sys.stderr)
            review = critique_text(script, prompt, style)
        if review is None:
            print(f"review {rnd}: no critic available, skipping round",
                  file=sys.stderr)
            scores.append(None)
            continue
        scores.append(review["score"])
        if review["score"] > best_score:
            best_script, best_score = script, review["score"]
        print(f"review {rnd}: score {review['score']}/10 "
              f"defects={review['defects']}", file=sys.stderr)
        if review["score"] >= 9:
            print(f"review {rnd}: score >= 9, stopping early", file=sys.stderr)
            break
        try:
            candidate = improve(script, review, prompt, style)
        except Exception as e:
            print(f"review {rnd}: improve call failed: {e}", file=sys.stderr)
            break
        ok, err = validate(candidate)
        if not ok:
            try:
                candidate = ask([
                    {"role": "system", "content": SYSTEM},
                    {"role": "user", "content":
                        f"That script failed validation:\n{err}\n"
                        f"Script:\n{candidate}\n"
                        "Fix it and output ONLY the corrected full script."},
                ])
                ok, err = validate(candidate)
            except Exception as e:
                print(f"review {rnd}: repair failed: {e}", file=sys.stderr)
                ok = False
        if ok:
            script = candidate
            print(f"review {rnd}: improved script accepted", file=sys.stderr)
        else:
            print(f"review {rnd}: improved script invalid, keeping previous",
                  file=sys.stderr)
    # Final candidate after last improve is unscored; prefer best scored
    # unless the last improve came from a low score and geometry is connected.
    if best_score >= 7:
        print(f"keeping best-scored script ({best_score}/10)", file=sys.stderr)
        return best_script, scores
    return script, scores


def slugify(text, fallback):
    slug = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    return slug[:48] or fallback


def main():
    title = os.environ.get("ISSUE_TITLE", "")
    body = os.environ.get("ISSUE_BODY", "")
    prompt = title.removeprefix("[chat3d]").strip()
    style = ""
    for line in body.splitlines():
        if line.startswith("prompt:"):
            prompt = line.removeprefix("prompt:").strip() or prompt
        if line.startswith("style:"):
            style = line.removeprefix("style:").strip()
    if not prompt:
        print("empty prompt", file=sys.stderr)
        return 1

    user = f"Object: {prompt}\nStyle: {style or 'clean, minimal'}"
    messages = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": user},
    ]
    script = ask(messages)
    ok, err = validate(script)
    if not ok:
        messages.append({"role": "assistant", "content": script})
        messages.append({
            "role": "user",
            "content": f"That script failed validation:\n{err}\n"
                       "Fix it and output ONLY the corrected full script.",
        })
        script = ask(messages)
        ok, err = validate(script)
        if not ok:
            print(f"validation failed after repair: {err}", file=sys.stderr)
            return 1

    script, scores = review_loop(script, prompt, style)
    print(f"review scores: {scores}", file=sys.stderr)

    registry_path = ROOT / "models" / "registry.json"
    registry = json.loads(registry_path.read_text()) if registry_path.exists() else []
    base = slugify(prompt, f"model-{len(registry) + 1}")
    slug, n = base, 2
    while any(m["slug"] == slug for m in registry):
        slug = f"{base}-{n}"
        n += 1
    entry = {
        "slug": slug,
        "title": prompt[:60],
        "prompt": prompt,
        "style": style,
        "script": script,
        "reviews": scores,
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
