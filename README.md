# A fabric is a score

![still](still.png)

A loom in code that plays drum and bass. The threads play the drums, the sound re weaves the threads.

**Warning: the clip contains flashing images.**

## Run

Needs Python 3 and ffmpeg.

```
pip install -r requirements.txt
python3 make.py
```

Result: `a-fabric-is-a-score.mp4`, 7 seconds, 1080 × 1920, 30 fps, 171 BPM.

## How it works

16 warp threads are the 16 steps of a bar. 30 weft threads belong to kick, snare, hats, ghost notes, reese and sub. For every step:

1. **Read.** Threads on top are the hits.
2. **Play.** The hits are synthesized from sine, saw and noise. No samples.
3. **Measure.** The spectrum of the sound that was just made.
4. **Write.** The energy per band decides which crossings flip, half a bar ahead.

Set by hand: opening beat, order of the layers, camera, cuts, stutters and some of the snare rolls. The feedback does the rest. The random seed is fixed, so the same code gives the same clip.

## Files

| File | |
|---|---|
| `loom.py` | cloth, sound and feedback |
| `draw.py` | the picture |
| `make.py` | runs both and cuts the loop |

## Play with it

In `loom.py`: `base` is the opening beat, `T` in seconds is one beat, `int(z)%3` is the strength of the feedback (2 is wilder, 5 is calmer).
In `draw.py`: `KEY` is the camera, `BL` is the blue.

Changing `T` also changes the length of the music. The clip stays at 7 seconds, 20 beats fit at 0.35.

## Credits

Christoph Grünberger, 2026. Code written with Claude.
