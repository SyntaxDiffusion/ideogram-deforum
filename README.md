# ideogram-deforum

Deforum's loop, painted by [Ideogram 4.6](https://github.com/ideogram-oss/ideogram4.6). Every frame is the last one, moved by the camera and repainted a little, while the prompts travel from place to place.

![Flying at a stained glass window that says DEFORUM IS BACK, and through it into a canyon of giant flowers](docs/deforum_is_back.webp)

![Ten moments from the same flight: the window, flowers, water lilies, an ocean wave, the inside of a giant clock, space](docs/deforum_is_back.jpg)

*From `flights/deforum_is_back.json`: 16.5 seconds that end where they began. It was flown in stretches with `--resume`, so your copy will differ in the details. The sudden changes on the beat are written into its schedule: strength drops to almost nothing for one frame. By default there are no cuts, and places melt into each other [like this](docs/forest_to_tunnel.webp).*

- **Real camera schedules.** X, Y, Z, rotation and zoom, in the same `"0:(0), 30:(5*sin(t/10))"` format Deforum uses.
- **Prompt travel.** Two prompts are blended inside the model, so one thing turns into the other: ferns curl into fossils, crystals grow into coral.
- **Nothing smears.** Whatever the camera uncovers is invented by the model instead of being stretched from the edge.
- **Seamless loops.** The film can end exactly where it began.
- **It holds up.** Colour and detail survive hundreds of frames, as long as you keep flying.

## Quick start

You need an NVIDIA card with 24 GB (a flight uses up to 18 of them), Python 3.10 or newer, [ffmpeg](https://ffmpeg.org/download.html), and about 30 GB of disk space.

**1. Get access to the model.** Open [Ideogram-4.6-dev-fp8](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev-fp8) on Hugging Face and accept the licence.

**2. Install.**

```bash
git clone https://github.com/SyntaxDiffusion/ideogram-deforum
cd ideogram-deforum
pip install torch --index-url https://download.pytorch.org/whl/cu130
pip install -r requirements.txt
hf auth login
```

**3. Fly.**

```bash
python -m ideogram_deforum flights/first_flight.json
```

After about 5 minutes on an RTX 4090 this film is in `out/first_flight/first_flight.mp4`. The very first time, about 21 GB of model weights are downloaded before that.

![The leaves of a forest path turning into crystals](docs/first_flight.webp)

| Flight in this repository | Length | RTX 4090 |
|---|---|---|
| `first_flight.json` | 3 s, a forest becomes a crystal cavern | 5 min |
| `forest_to_tunnel.json` | 2.7 s, [a forest path sinks into a tunnel of roots](docs/forest_to_tunnel.webp) | 5 min |
| `deforum_is_back.json` | 16.5 s, the film at the top, with lettering, steering and a loop | 25 min |
| `six_worlds.json` | 25.7 s: [forest, roots, crystals, corals, a neon city, clouds](docs/six_worlds.jpg) | 35 min |

## Make your own

A flight is one JSON file. This is all of `first_flight.json`:

```json
{
  "max_frames": 72,
  "translation_z": "0:(6)",
  "rotation_3d_z": "0:(0.4*cos(t/40))",
  "prompts": {
    "0": "Photograph, flying forward along a narrow path through a misty rainforest, giant mossy trees left and right, ferns, golden sunbeams, deep perspective, razor sharp.",
    "48": "Photograph, flying forward through a vast crystal cavern, giant glowing amethyst and turquoise crystals growing from the walls left and right, wet black rock, deep perspective, razor sharp."
  }
}
```

The camera flies forward and rolls gently. At frame 48 the cavern has fully arrived; it starts to come in 36 frames earlier. Copy the file, change the prompts, and then:

```bash
python -m ideogram_deforum flights/mine.json --check       # a second: what it will do, and what looks wrong
python -m ideogram_deforum flights/mine.json --until 24    # two minutes: the first second of film
python -m ideogram_deforum flights/mine.json               # the whole flight
python -m ideogram_deforum flights/mine.json --large       # the same film again at 1088x1920
```

### What makes a good flight

- **Describe places with a way through them**: a path, a tunnel, a canyon, an alley. When every place leads to the middle of the picture, one melts into the next.
- **Keep moving forward.** `translation_z` between 5 and 7 is a calm, steady flight. Things that stay in view for long slowly turn into illustrations.
- **Give each place 80 to 100 frames.** Faster changes work, but there is less to look at.
- **Swing the roll.** `0.4*cos(t/60)` leans left and right around level. A constant roll ends upside down.
- **Turn on `steer` for long flights.** Otherwise the camera follows your schedule even when it leads into a wall.

## Settings

The names and the format are Deforum's. Old settings files work; what this version does not know is listed and skipped, and so is everything after `--neg` in a prompt.

| Setting | Default | |
|---|---|---|
| `max_frames`, `fps` | 120, 24 | length of the film |
| `W`, `H` | 576, 1024 | size, in multiples of 16 |
| `seed` | 1 | another seed is another film |
| `prompts` | | `{"frame": "text"}`. The frame is where the prompt has fully arrived |
| `travel` | 36 | how many frames before that it starts to come in. As a schedule, every prompt gets its own: `"0:(36), 200:(14)"` |
| `animation_mode` | `3D` | `3D` moves through the picture's depth, `2D` moves it like a sheet of paper |
| `translation_z` | 0 | 3D: forward |
| `translation_x`, `translation_y` | 0 | 3D: camera right and up. 2D: picture right and down, in pixels |
| `rotation_3d_x`, `_y`, `_z` | 0 | tilt, turn and roll, in degrees per frame |
| `zoom`, `angle` | 1, 0 | the 2D versions |
| `steer` | 0 | 0 follows your schedule exactly, 1 also turns the camera gently towards the deepest part of the picture |
| `strength_schedule` | 0.6 | how much of the last frame survives |
| `travel_strength` | 0.35 | with a single strength for the whole flight, it is lowered to this while a new prompt comes in |
| `noise_schedule` | 0.065 | noise added before each repaint. The model turns it into detail |
| `loop` | 0 | how many frames at the end lead back to the first picture, so that the film runs in circles, for example 60. The last prompt should describe the same place as the first |
| `diffusion_cadence` | 2 | paint every second frame, move the ones in between |
| `optical_flow_cadence` | `None` | `DIS Medium` (or `DIS Fine`, `DIS Fast`, `DIS UltraFast`): the frames in between slide along the optical flow from one repaint to the next instead of only crossing over. Smoothest with a cadence of 3 or 4, which also paints fewer frames |
| `hybrid_motion` | `None` | `Optical Flow`: the picture also moves the way the content of a video moves, frame by frame. Set the camera to 0 to let the video alone drive it |
| `video_init_path` | | the video for `hybrid_motion`. Its middle is cut to the format; a shorter video starts again |
| `hybrid_flow_method` | `DIS Medium` | how the video's flow is measured, as for `optical_flow_cadence` |
| `steps` | 12 | 12 looks real, 7 is faster and slowly turns things into cartoons |
| `palettes` | `travel` | every prompt brings its own colours. `first` keeps the colours of frame 0, like Deforum |
| `color_amount` | 0.6 | how firmly the colours are held. Lower it while something small and bright grows until it fills the picture |
| `margin` | `auto` | pixels to paint beyond the picture: `[left, right, top, bottom]` |

**Prompts** are plain sentences. For lettering in an exact spot, a prompt can also be one of [Ideogram's structured captions](https://github.com/ideogram-oss/ideogram4.6/blob/main/docs/prompting.md), written as a JSON object instead of a text.

**Schedules** are `"frame:(value)"` pairs: `"0:(0), 30:(5), 60:(0)"`. Plain numbers are joined by straight lines. A value can also be a formula of `t` (this frame), `max_f` (the last frame) and `s` (the seed), with `sin`, `cos`, `tan`, `exp`, `log`, `sqrt`, `abs`, `min`, `max`, `tanh`, `floor`, `ceil`, `where` and `pi`; it then runs until the next key. A key can be a formula too: `"max_f-10"`. To hold a number until a formula starts, add a key right before it: `"0:(0), 95:(0), 96:(8*sin(t/9))"`.

## Commands

| | |
|---|---|
| `--check` | only read the flight and warn about mistakes. Needs no graphics card |
| `--until 24` | stop after 24 frames |
| `--first picture.png` | start from your own picture (its middle is cut to the format) |
| `--resume 336` | keep everything before frame 336 and fly on from there with the settings as they are now. In a film with `loop`, the way back to the first picture is always flown again |
| `--large` | paint the finished flight again at 1088x1920. Shapes stay as they are, texture is added |
| `--large --frames 0-299` | only these frames, so that two cards can share the work |
| `--music song.wav --from 86.2` | put a song under the film, starting 86.2 seconds in. If it is too short, the rest is silent |
| `--film` | paint nothing, only put the finished frames together again, for example with another song. With `--large` for the large ones |
| `--gpu 1` | use another card |
| `--out folder` | where to put everything (default `out/<name of the flight>`) |

In the output folder: the film, `frames/` with every frame, `still_0.png` and so on (one picture per prompt, for its colours), and `camera.json`, the moves as they were really flown.

## When something goes wrong

| | |
|---|---|
| `404` or `GatedRepoError` | the licence is not accepted yet, or you are not logged in: `hf auth login` |
| PyTorch finds no NVIDIA card | install it again with the `--index-url` line above |
| `CUDA out of memory` | close other programs that use the card, or make the picture smaller, for example 448x768 |
| The old place does not let go | lower `travel_strength` to 0.25, or make `travel` longer. Lettering and flat walls hold on hardest: fly at them fast, and let `strength_schedule` drop to 0.06 for one painted frame. That is close to a cut, so put it on a beat |
| The camera runs into a wall | `"steer": "0:(1)"` |
| Things turn into illustrations | fly faster, or lower `strength_schedule` to 0.5 |
| Dark dirt creeps into bright areas | lower `color_amount` to 0.25 for that part |
| It flickers too much | raise `strength_schedule` to 0.7 |

## What is different from Deforum

The camera is the same. `tests/test_camera.py` checks it against numbers from Deforum's own code on all six axes. These parts are new, because a flow model needs them:

1. **Uncovered places are invented.** Deforum fills them by stretching the edge, and with x and y moves those streaks never go away. Here a margin is painted beyond the picture, and new ground starts from pure noise next to what is already there.
2. **Near things slide over the background.** Deforum looks up depth at the place a pixel lands on, which pulls the background out into threads behind tree trunks. Here the depth moves first.
3. **Every prompt has its own colours**, taken from one still. Deforum holds everything to the colours of frame 0.
4. **Colour matching is exactly neutral.** An error of one level per frame is a different film after a minute.
5. **The camera can find the way.** With `steer`, long flights keep heading for the opening ahead.
6. **Strength on Ideogram's clock.** A flow model settles the layout very early, so Deforum's numbers are translated: 0.5 becomes 0.20, 0.65 becomes 0.28, 0.8 becomes 0.40.

## Speed and limits

576x1024, 12 steps, cadence 2: 3 to 4 seconds per frame on an RTX 4090, about twice that on an RTX 3090 Ti. Frames depend on each other, so one flight uses one card. `--large` takes about 6 seconds per frame on the 4090 and 12 on the 3090 Ti, and two cards can share it.

Depth is estimated from every picture, so very fast sideways moves can still tear thin things. Of hybrid video only the motion is supported (`hybrid_motion`), not compositing the video into the picture; ControlNet, masks and Parseq are not supported. `hybrid_motion` does not work with `loop` yet.

## For agents

[AGENTS.md](AGENTS.md) has the short version: what to run in which order, how to tell that it worked, and where things are in the code.

## Licences

The code here is MIT. Ideogram's code is Apache-2.0. **The Ideogram 4.6 weights have their own non-commercial licence** with an exception for small companies; read it before you sell anything you make. Depth Anything V2 Small is Apache-2.0.

## Thanks

To [Deforum](https://github.com/deforum/sd-webui-deforum) and Disco Diffusion for the idea and the camera, and to the Deforum team for optical flow cadence and hybrid motion, to [XLabs](https://github.com/XLabs-AI/deforum-x-flux) for the first Flux version, and to Ideogram for opening the weights. No code was copied from them.
