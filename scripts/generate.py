#!/usr/bin/env python3
"""chat3d generation: issue -> Nemotron Forma-Pipe script -> validated model JSON.

Runs inside GitHub Actions. Reads ISSUE_TITLE / ISSUE_BODY / NVIDIA_API_KEY
from the environment. Writes models/<slug>.json, updates models/registry.json,
and prints the slug + title for the workflow to comment back on the issue.
"""
import json
import os
import re
import subprocess
import sys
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
- Parts must overlap or touch the combined solid (no floating disjoint pieces).
- Keep it recognizable and clean: 5-25 lines. Prefer box/cyl/cone/sphere/torus
  with bevel for softened edges. Add color(...) on the final part when a
  natural color fits the request.
- Mechanical/architectural geometry only; no organic sculpting."""


def ask(messages):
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
    with urllib.request.urlopen(req, timeout=180) as resp:
        data = json.loads(resp.read())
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
