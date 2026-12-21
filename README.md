# chat3d

**Describe an object. Get a real 3D model.**

chat3d is a tiny static gallery where every model is generated from a text
description: an LLM (Nemotron) writes a [Forma-Pipe](https://github.com/wrong-nebula/forma)
script, and the [Forma](https://github.com/wrong-nebula/forma) WASM engine
builds the mesh right in your browser. Click a model to see it floating in a
three.js viewer, rotate it, and download it as **GLB, OBJ, or STL** — watertight
meshes you can print, not screenshots.

Live gallery: https://ohad-apps.github.io/chat3d/

## How it works

1. On the site, press **+**, describe the object, pick a style.
2. That opens a prefilled GitHub issue (`[chat3d] …`) in this repo. Submit it.
3. A GitHub Actions workflow sends the description to Nemotron
   (`nvidia/nemotron-3.5-super-vl-120b-a12b`) with the Forma-Pipe language
   reference as its system prompt.
4. The returned script is validated by actually running Forma; on failure the
   error goes back to the model for one repair round.
5. The script is committed to `models/`, the issue gets a link and closes,
   and the model appears in the gallery. The mesh itself is generated
   client-side from the script every time — the repo stores text, not binaries.

No API key ever reaches the browser. Generation runs inside Actions using the
`NVIDIA_API_KEY` secret.

## Run your own

Fork the repo, enable GitHub Pages (source: GitHub Actions), and add an
`NVIDIA_API_KEY` secret (repo secret, or an organization secret shared with
the repo). A free key from [NVIDIA's API catalog](https://build.nvidia.com)
works. That's it — the gallery, generator, and deploy workflows are all here.

## Notes

- Forma is strong at mechanical and architectural geometry — furniture,
  lamps, buildings, simple vehicles, objects. Organic shapes (characters,
  animals) are out of scope.
- Models are only as good as the script; the gallery shows the Forma-Pipe
  source of every model, so you can tweak and re-export.

## Credits & license

Built on [Forma](https://github.com/wrong-nebula/forma) by wrong-nebula
(`forma-3d` npm package, GPL-3.0-or-later — loaded from CDN at runtime, not
bundled) and [three.js](https://threejs.org). This repo's own code is MIT.
