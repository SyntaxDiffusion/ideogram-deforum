# For agents

This repository turns one JSON file (a "flight") into a film: Deforum's feedback loop, painted by Ideogram 4.6. Settings, defaults and schedule syntax are in [README.md](README.md#settings).

## Is the machine ready?

```bash
nvidia-smi            # an NVIDIA card with 24 GB, and nothing big running on it
ffmpeg -version
hf auth whoami        # logged in, and the licence of ideogram-ai/Ideogram-4.6-dev-fp8 accepted in the browser
```

Accepting the licence and `hf auth login` are for the person, not for you. Installing is in the README under Quick start.

## Make a film

1. **Write the flight** to `flights/<name>.json`. Start from `flights/first_flight.json`: `max_frames`, a `translation_z` schedule and two or more `prompts` are enough. Leave out everything you do not want to change.
2. **Check it.** `python -m ideogram_deforum flights/<name>.json --check` takes a second and needs no graphics card. Exit code 1 means it cannot start, and the reasons are printed. Fix every line that starts with `warning:` unless you meant it.
3. **Take a quick look.** Add `--until 24`, then open `out/<name>/frames/00000.png` and `00023.png`. Does the picture show the place from the prompt, with a way ahead?
4. **Fly.** Without options. It runs for 3 to 4 seconds per frame on an RTX 4090 (600 frames: about 35 minutes), so start it in the background. It prints `frame N, X s per frame` every 24 frames. The last line is the path of the film; anything else at the end means it failed.
5. **Look at frames from every place** before you say it worked: a flight can finish and still have flown into a wall.
6. **Large version, if wanted.** `--large` paints the finished film again at 1088x1920.
7. **Music, if wanted.** `--film --music song.wav` puts a song under finished frames in seconds. Add `--large` for the large film.

| Written to `out/<name>/` | |
|---|---|
| `<name>.mp4`, `<name>_large.mp4` | the films |
| `frames/00000.png` ... | every frame |
| `large/00000.png` ... | every large frame |
| `camera.json` | every curve as it was really flown, steering included |

## Rules that save you a failed render

- Every prompt describes a place with a way through it (path, tunnel, canyon, alley, cavern) and says "flying forward" and "deep perspective". Flat walls and single objects drift into illustrations.
- `translation_z` 5 to 7. Keep x and y below 2 in 3D.
- Prompts 80 to 100 frames apart, `travel` 36 to 50, and never longer than the gap between two prompts.
- Roll and turn swing: `0.4*cos(t/60)`, not a constant. The numbers are degrees per frame and add up.
- More than 200 frames: `"steer": "0:(1)"`.
- One strength for the whole flight is lowered by itself while prompts change. If you write your own `strength_schedule` with several keys, you have to lower it to 0.3-0.4 there yourself.
- A film that loops: `"loop": 60` and the first prompt again as the last one, with its key at `max_frames` minus 60.
- Words in the picture: use one of Ideogram's structured captions as the prompt (a JSON object with a `text` element and its `bbox`), and slow the camera down where they should be read.
- No cuts unless they are wanted: a `strength_schedule` below 0.15 replaces the picture at once. The defaults never go there.
- One flight per card. Never start a second one on a busy card.

## Change a flight without starting over

Edit the JSON and add `--resume N`. Everything before frame N stays, and the flight goes on from there with the new settings. Copy the output folder first if the old version should survive, and point to the copy with `--out`.

## The code

| | |
|---|---|
| `ideogram_deforum/__main__.py` | the command line |
| `check.py` | `--check` |
| `schedules.py` | defaults, schedule strings, prompt travel |
| `camera.py` | 2D and 3D moves, what they uncover, steering, margins |
| `picture.py` | colours, noise, sharpening, frames in between |
| `model.py` | Ideogram, reduced to what the loop needs |
| `depth.py` | how near every pixel is |
| `flight.py` | the loop |
| `circle.py` | `loop`: the way back to the first picture |
| `enlarge.py` | `--large` |

`pip install pytest`, then `python -m pytest -q`: a second, no graphics card, no weights. `tests/deforum_camera.json` holds numbers from Deforum's own code; `camera.displacement` has to keep matching them.

Do not commit `out/`, `cache/` or model weights.
