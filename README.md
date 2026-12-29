# ideogram-deforum

Deforum's loop, painted by [Ideogram 4.6](https://github.com/ideogram-oss/ideogram4.6). Every frame is the last one, moved by the camera and repainted a little, while the prompts travel from place to place.

![A forest path turning into a tunnel of roots](docs/forest_to_tunnel.webp)

![Ten moments from one flight: forest, roots, crystals, a sunken temple, a neon city, the sky and the forest again](docs/six_worlds.jpg)

*Ten moments from `flights/six_worlds.json`: 617 frames without a cut. The second half was flown again once with `--resume`.*

- **Real camera schedules.** `translation_x`, `translation_y`, `translation_z`, `rotation_3d_x/y/z`, `zoom` and `angle`, in the same `"0:(0), 30:(5*sin(t/10))"` format Deforum uses.
- **Prompt travel.** Two prompts are blended inside the model, so one thing turns into the other: ferns curl into fossils, crystals grow into coral.
- **Nothing smears.** Whatever the camera uncovers is invented by the model instead of being stretched from the edge.
- **It holds up.** Colour and detail survive hundreds of frames, as long as you keep flying.

## Install

You need an NVIDIA card with 24 GB, Python 3.10 or newer, and ffmpeg.

```bash
git clone https://github.com/SyntaxDiffusion/ideogram-deforum
cd ideogram-deforum
pip install torch --index-url https://download.pytorch.org/whl/cu130
pip install -r requirements.txt
```

The model weights are not in this repository. Open [ideogram-ai/Ideogram-4.6-dev-fp8](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev-fp8), accept the licence, then run `hf auth login`. The first flight downloads about 21 GB.

## Fly

```bash
python -m ideogram_deforum flights/forest_to_tunnel.json
```

The frames and the film end up in `out/forest_to_tunnel`.

| Option | |
|---|---|
| `--until 24` | stop after 24 frames, for a quick look |
| `--first picture.png` | start from your own picture (its middle is cut to the format) |
| `--resume 336` | keep everything before frame 336 and fly on from there with the settings as they are now |
| `--music song.wav --from 86.2` | put a song under it, starting 86.2 seconds in |
| `--large` | paint the finished flight again at 1088x1920. Shapes stay as they are, texture is added |
| `--large --frames 0-299` | only these frames, so that two cards can share the work |
| `--gpu 1` | use another card |
| `--out folder` | where to put everything |

## Write a flight

A flight is a JSON file with Deforum's own setting names. This one goes forward, sinks, and rolls slowly while a forest becomes a tunnel:

```json
{
  "max_frames": 64,
  "translation_z": "0:(5)",
  "translation_y": "0:(0), 14:(-1.6), 50:(-1.6), 63:(0)",
  "rotation_3d_z": "0:(0.35*sin(t/26))",
  "strength_schedule": "0:(0.6), 16:(0.6), 26:(0.4), 44:(0.4), 54:(0.6)",
  "prompts": {
    "0": "a misty rainforest with a narrow path leading straight ahead ...",
    "46": "inside a winding underground tunnel, thick tangled roots ..."
  },
  "travel": 30
}
```

| Setting | Default | |
|---|---|---|
| `animation_mode` | `3D` | `3D` moves through the picture's depth, `2D` moves it like a sheet of paper |
| `translation_x`, `translation_y` | 0 | 3D: camera right and up. 2D: picture right and down, in pixels |
| `translation_z` | 0 | 3D: camera forward. 4 to 6 is a calm flight |
| `rotation_3d_x`, `_y`, `_z` | 0 | tilt, turn and roll, in degrees per frame |
| `zoom`, `angle` | 1, 0 | the 2D versions |
| `strength_schedule` | 0.65 | how much of the last frame survives. Lower it to about 0.4 while prompts travel |
| `noise_schedule` | 0.065 | noise added before each repaint. The model turns it into detail |
| `diffusion_cadence` | 2 | paint every second frame, move the ones in between |
| `steps` | 12 | 12 looks real, 7 is faster and slowly turns things into cartoons |
| `steer` | 0 | 0 follows your schedule exactly. 1 also turns the camera gently towards the deepest part of the picture, so that a long flight does not end at a wall |
| `travel` | 36 | how many frames before its key a new prompt starts to come in |
| `margin` | `auto` | how far to paint beyond the picture on each side |

Formulas know `t` (this frame), `max_f` (the last frame) and `s` (the seed). As in Deforum, a plain number ramps in a straight line to the next key. To hold a value until a formula starts, add a key right before it: `"0:(0), 95:(0), 96:(8*sin(t/9))"`.

**Prompts that fly well** describe a place with a way through it: a path, a tunnel, a canyon, an alley. When every place leads to the middle of the picture, one melts into the next without breaking the flight.

## What is different from Deforum

The camera is the same. `tests/test_camera.py` checks it against numbers from Deforum's own code on all six axes. These parts are new, because a flow model needs them:

1. **Uncovered places are invented.** Deforum fills them by stretching the edge, and with x and y moves those streaks never go away. Here a margin is painted beyond the picture, and new ground starts from pure noise next to what is already there.
2. **Near things slide over the background.** Deforum looks up depth at the place a pixel lands on, which pulls the background out into threads behind tree trunks. Here the depth moves first.
3. **Every prompt has its own colours.** Deforum holds everything to the colours of frame 0. Here each prompt gets one still, and the palette travels with the prompt. Use `"palettes": "first"` for the old behaviour.
4. **Colour matching that is exactly neutral.** An error of one level per frame is a different film after a minute.
5. **A camera that can find the way.** With `steer`, long flights keep heading for the opening ahead. The moves as they were really flown are saved in `camera.json`.
6. **Strength on Ideogram's clock.** A flow model settles the layout very early, so Deforum's numbers are translated: 0.5 becomes 0.20, 0.65 becomes 0.28, 0.8 becomes 0.40.

## Speed

576x1024, 12 steps, cadence 2, on an RTX 4090: about 3 seconds per frame, up to 4 while two prompts are blended. An RTX 3090 Ti takes about twice as long. Frames depend on each other, so one flight uses one card. `--large` takes about 6 seconds per frame on the 4090 and 12 on the 3090 Ti, and two cards can share it.

## Limits

- Things that stay in view for a long time slowly turn into illustrations. Keep moving forward, and lower the strength when that happens.
- 3D depth is estimated from every picture, so very fast sideways moves can still tear thin things.
- Settings for hybrid video, ControlNet, masks and Parseq are not supported. They are listed and skipped.
- Every flight is a new dream. A different seed, size or card gives a different film.

## Licences

The code here is MIT. Ideogram's code is Apache-2.0. **The Ideogram 4.6 weights have their own non-commercial licence** with an exception for small companies; read it before you sell anything you make. Depth Anything V2 Small is Apache-2.0.

## Thanks

To [Deforum](https://github.com/deforum/sd-webui-deforum) and Disco Diffusion for the idea and the camera, to [XLabs](https://github.com/XLabs-AI/deforum-x-flux) for the first Flux version, and to Ideogram for opening the weights. No code was copied from them.
