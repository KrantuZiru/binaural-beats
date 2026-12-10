# Binaural Beats

A small desktop app that plays binaural beats in real time. You tune it with rotary knobs.

- **Left ear** = carrier − beat/2, **right ear** = carrier + beat/2. Use headphones.
- Knobs: carrier, beat, volume, pink noise, balance.
- Presets for the Delta, Theta, Alpha, Beta and Gamma bands.
- Export a WAV of any length (1–180 min) with fade in/out.

## Run

```
pythonw binaural_beats.pyw
```

Needs Python 3 with `numpy` and `sounddevice`. If they're missing, the app offers to install them.

## Knob controls

| Action | Effect |
|---|---|
| Drag up/down | adjust |
| Shift + drag | fine adjust |
| Mouse wheel | step |
| Double-click | type an exact value |
| Right-click | reset |

Space bar plays and stops.
