"""
Binaural Beat Generator
-----------------------
A GUI app (no console window - run as .pyw) that generates real-time binaural
beats with rotary knobs for tuning.

Left ear  = carrier - beat/2
Right ear = carrier + beat/2
Your brain perceives the difference (the "beat") - HEADPHONES REQUIRED.

Controls on each knob:
  * Drag up/down          - adjust
  * Shift + drag          - fine adjust
  * Mouse wheel           - step
  * Double-click          - type an exact value
  * Right-click           - reset to default

Dependencies: numpy, sounddevice  (the app offers to install them if missing)
"""

import os
import sys
import math
import queue
import threading
import wave
import tkinter as tk
from tkinter import messagebox, simpledialog, filedialog


# ----------------------------------------------------------------------------
# Dependency check (GUI prompt, no console)
# ----------------------------------------------------------------------------
def _ensure_deps():
    missing = []
    try:
        import numpy  # noqa: F401
    except ImportError:
        missing.append("numpy")
    try:
        import sounddevice  # noqa: F401
    except ImportError:
        missing.append("sounddevice")
    except OSError as e:
        # installed, but the PortAudio library can't load - pip won't fix that
        root = tk.Tk()
        root.withdraw()
        messagebox.showerror("Audio library missing",
                             "sounddevice is installed but PortAudio could not be loaded:\n\n"
                             + str(e))
        root.destroy()
        sys.exit(1)
    if not missing:
        return

    root = tk.Tk()
    root.withdraw()
    if not messagebox.askyesno(
        "Missing packages",
        "This app needs: " + ", ".join(missing) + "\n\nInstall them now with pip?",
    ):
        root.destroy()
        sys.exit(0)

    import subprocess
    exe = sys.executable
    # pythonw.exe -> python.exe for pip, but still hide the window
    if exe.lower().endswith("pythonw.exe"):
        alt = exe[:-len("pythonw.exe")] + "python.exe"
        if os.path.exists(alt):
            exe = alt
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    try:
        r = subprocess.run(
            [exe, "-m", "pip", "install", *missing],
            capture_output=True, text=True, creationflags=flags,
        )
        ok = r.returncode == 0
        err = r.stderr[-800:]
    except Exception as e:  # noqa: BLE001
        ok, err = False, str(e)

    if not ok:
        messagebox.showerror("Install failed", "pip install failed:\n\n" + err)
        root.destroy()
        sys.exit(1)

    messagebox.showinfo("Installed", "Packages installed. The app will now restart.")
    root.destroy()
    subprocess.Popen([sys.executable, os.path.abspath(__file__)], creationflags=flags)
    sys.exit(0)


_ensure_deps()

import numpy as np          # noqa: E402
import sounddevice as sd    # noqa: E402


# ----------------------------------------------------------------------------
# Audio synthesis
# ----------------------------------------------------------------------------
SAMPLE_RATE = 48000
TWO_PI = 2.0 * math.pi


def make_pink_noise(seconds=12, sr=SAMPLE_RATE, seed=1):
    """Loopable pink noise via spectral shaping (1/sqrt(f) amplitude)."""
    n = int(seconds * sr)
    rng = np.random.default_rng(seed)
    spec = np.fft.rfft(rng.standard_normal(n))
    f = np.fft.rfftfreq(n, 1.0 / sr)
    f[0] = f[1]
    spec /= np.sqrt(f)
    spec[f < 20] = 0  # remove sub-audio rumble
    x = np.fft.irfft(spec, n)
    x /= np.max(np.abs(x)) + 1e-12
    return (x * 0.9).astype(np.float32)


class Synth:
    """Stateful binaural synthesizer with click-free parameter smoothing."""

    SMOOTH_TIME = 0.06  # seconds for parameters to glide to new values

    def __init__(self, sr=SAMPLE_RATE, noise=None):
        self.sr = sr
        self.target = {"carrier": 200.0, "beat": 10.0, "volume": 0.5,
                       "noise": 0.0, "balance": 0.0}
        self.cur = dict(self.target)
        self.env = 0.0          # fade envelope 0..1
        self.env_target = 0.0
        self.ph_l = 0.0
        self.ph_r = 0.0
        self.noise = noise if noise is not None else make_pink_noise()
        self.noise_pos = 0

    def set(self, key, value):
        self.target[key] = float(value)

    def render(self, n):
        sr = self.sr
        a = 1.0 - math.exp(-n / (sr * self.SMOOTH_TIME))

        ramps = {}
        for k in self.cur:
            start = self.cur[k]
            end = start + (self.target[k] - start) * a
            ramps[k] = np.linspace(start, end, n, endpoint=False)
            self.cur[k] = end

        # Fade envelope (~150 ms full swing) for click-free start/stop
        step = n / (sr * 0.15)
        e0 = self.env
        if self.env_target > e0:
            e1 = min(self.env_target, e0 + step)
        else:
            e1 = max(self.env_target, e0 - step)
        env = np.linspace(e0, e1, n, endpoint=False)
        self.env = e1

        carrier, beat = ramps["carrier"], ramps["beat"]
        f_l = carrier - beat * 0.5
        f_r = carrier + beat * 0.5

        ph_l = self.ph_l + np.cumsum(f_l) * (TWO_PI / sr)
        ph_r = self.ph_r + np.cumsum(f_r) * (TWO_PI / sr)
        self.ph_l = float(ph_l[-1] % TWO_PI)
        self.ph_r = float(ph_r[-1] % TWO_PI)

        left = np.sin(ph_l)
        right = np.sin(ph_r)

        # Balance: -1 = left louder, +1 = right louder (equal-power-ish)
        bal = ramps["balance"]
        g_l = np.minimum(1.0, 1.0 - bal)
        g_r = np.minimum(1.0, 1.0 + bal)

        vol = ramps["volume"] ** 2  # perceptual-ish curve
        nz_lvl = ramps["noise"] ** 2

        idx = (self.noise_pos + np.arange(n)) % len(self.noise)
        nz = self.noise[idx]
        self.noise_pos = int((self.noise_pos + n) % len(self.noise))

        out = np.empty((n, 2), dtype=np.float32)
        out[:, 0] = (left * g_l * 0.5 + nz * nz_lvl * 0.5) * vol * env
        out[:, 1] = (right * g_r * 0.5 + nz * nz_lvl * 0.5) * vol * env
        np.clip(out, -1.0, 1.0, out=out)
        return out


class AudioEngine:
    def __init__(self):
        self.synth = Synth()
        self.stream = None
        self._stop_job = None

    def _callback(self, outdata, frames, _time, _status):
        outdata[:] = self.synth.render(frames)

    @property
    def playing(self):
        return self.stream is not None and self.synth.env_target > 0

    def start(self):
        if self.stream is None:
            self.stream = sd.OutputStream(
                samplerate=SAMPLE_RATE, channels=2, dtype="float32",
                blocksize=1024, callback=self._callback,
            )
            self.stream.start()
        self.synth.env_target = 1.0

    def stop(self, tk_root):
        self.synth.env_target = 0.0
        # close the stream after the fade-out has finished
        if self._stop_job:
            tk_root.after_cancel(self._stop_job)
        self._stop_job = tk_root.after(300, self._close)

    def _close(self):
        self._stop_job = None
        if self.stream is not None and self.synth.env_target == 0.0:
            self.stream.stop()
            self.stream.close()
            self.stream = None

    def shutdown(self):
        if self.stream is not None:
            try:
                self.stream.abort()
                self.stream.close()
            except Exception:  # noqa: BLE001
                pass
            self.stream = None


# ----------------------------------------------------------------------------
# Knob widget
# ----------------------------------------------------------------------------
BG = "#14161b"
PANEL = "#1c1f26"
TRACK = "#2b2f39"
TEXT = "#e6e8ee"
SUBTEXT = "#8a90a0"


class Knob(tk.Canvas):
    START_ANGLE = 225   # degrees (tk: counter-clockwise from 3 o'clock)
    SWEEP = 270

    def __init__(self, master, label, vmin, vmax, value, unit="", log=False,
                 fmt="{:.1f}", color="#5ac8fa", command=None, size=128):
        # scale with display DPI so the text (which Tk scales) still fits
        size = int(size * max(1.0, master.winfo_fpixels("1i") / 96.0))
        self.scale = size / 128.0
        super().__init__(master, width=size, height=size + int(26 * self.scale), bg=PANEL,
                         highlightthickness=0, cursor="sb_v_double_arrow")
        self.label, self.unit, self.fmt = label, unit, fmt
        self.vmin, self.vmax, self.log = vmin, vmax, log
        self.color, self.command, self.size = color, command, size
        self.default = value
        self.p = self._to_norm(value)
        self._drag = None

        self.bind("<ButtonPress-1>", self._press)
        self.bind("<B1-Motion>", self._motion)
        self.bind("<Double-Button-1>", self._type_value)
        self.bind("<Button-3>", lambda e: self.set(self.default))
        self.bind("<MouseWheel>", self._wheel)                 # Windows / macOS
        self.bind("<Button-4>", lambda e: self._nudge(0.01))   # Linux
        self.bind("<Button-5>", lambda e: self._nudge(-0.01))
        self._draw()

    # -- value mapping ---------------------------------------------------
    def _to_norm(self, v):
        v = min(max(v, self.vmin), self.vmax)
        if self.log:
            return math.log(v / self.vmin) / math.log(self.vmax / self.vmin)
        return (v - self.vmin) / (self.vmax - self.vmin)

    def _from_norm(self, p):
        if self.log:
            return self.vmin * (self.vmax / self.vmin) ** p
        return self.vmin + p * (self.vmax - self.vmin)

    @property
    def value(self):
        return self._from_norm(self.p)

    def set(self, v, notify=True):
        self.p = self._to_norm(v)
        self._draw()
        if notify and self.command:
            self.command(self.value)

    def _set_norm(self, p):
        self.p = min(1.0, max(0.0, p))
        self._draw()
        if self.command:
            self.command(self.value)

    # -- input -----------------------------------------------------------
    def _press(self, e):
        self._drag = (e.y, self.p)

    def _motion(self, e):
        if not self._drag:
            return
        y0, p0 = self._drag
        fine = bool(e.state & 0x0001)  # Shift
        self._set_norm(p0 + (y0 - e.y) / (900.0 if fine else 180.0))

    def _wheel(self, e):
        self._nudge(0.01 if e.delta > 0 else -0.01)

    def _nudge(self, d):
        self._set_norm(self.p + d)

    def _type_value(self, _e):
        v = simpledialog.askfloat(
            self.label, f"Enter {self.label} ({self.vmin:g} - {self.vmax:g} {self.unit}):",
            initialvalue=round(self.value, 3), minvalue=self.vmin, maxvalue=self.vmax,
            parent=self,
        )
        if v is not None:
            self.set(v)

    # -- drawing ---------------------------------------------------------
    def _draw(self):
        self.delete("all")
        s = self.size
        k = self.scale
        pad = 14 * k
        x0, y0, x1, y1 = pad, pad, s - pad, s - pad
        cx, cy = s / 2, s / 2

        self.create_arc(x0, y0, x1, y1, start=self.START_ANGLE, extent=-self.SWEEP,
                        style="arc", outline=TRACK, width=8 * k)
        if self.p > 0.001:
            self.create_arc(x0, y0, x1, y1, start=self.START_ANGLE,
                            extent=-self.SWEEP * self.p, style="arc",
                            outline=self.color, width=8 * k)

        r_in = (s - 2 * pad) / 2 - 14 * k
        self.create_oval(cx - r_in, cy - r_in, cx + r_in, cy + r_in,
                         fill="#252932", outline="#323743", width=2 * k)

        ang = math.radians(self.START_ANGLE - self.SWEEP * self.p)
        px = cx + math.cos(ang) * (r_in - 6 * k)
        py = cy - math.sin(ang) * (r_in - 6 * k)
        self.create_line(cx + math.cos(ang) * (r_in - 22 * k), cy - math.sin(ang) * (r_in - 22 * k),
                         px, py, fill=self.color, width=3 * k, capstyle="round")

        self.create_text(cx, cy + 4 * k, text=self.fmt.format(self.value),
                         fill=TEXT, font=("Segoe UI", 12, "bold"))
        if self.unit:
            self.create_text(cx, cy + 20 * k, text=self.unit, fill=SUBTEXT,
                             font=("Segoe UI", 8))
        self.create_text(cx, s + 10 * k, text=self.label.upper(), fill=SUBTEXT,
                         font=("Segoe UI", 9, "bold"))


# ----------------------------------------------------------------------------
# Main window
# ----------------------------------------------------------------------------
PRESETS = [
    # name, carrier Hz, beat Hz, description
    ("Delta", 150.0, 2.0, "0.5-4 Hz  ·  deep sleep"),
    ("Theta", 200.0, 6.0, "4-8 Hz  ·  meditation, drowsy"),
    ("Alpha", 200.0, 10.0, "8-13 Hz  ·  relaxed, calm focus"),
    ("Beta", 250.0, 18.0, "13-30 Hz  ·  alert, active"),
    ("Gamma", 300.0, 40.0, "30-50 Hz  ·  high-level processing"),
]


def band_name(beat):
    if beat < 4:
        return "Delta"
    if beat < 8:
        return "Theta"
    if beat < 13:
        return "Alpha"
    if beat < 30:
        return "Beta"
    return "Gamma"


class App:
    def __init__(self, root):
        self.root = root
        self.engine = AudioEngine()
        self.synth = self.engine.synth

        root.title("Binaural Beat Generator")
        root.configure(bg=BG)
        root.resizable(False, False)
        root.protocol("WM_DELETE_WINDOW", self._on_close)

        # -- header --------------------------------------------------------
        hdr = tk.Frame(root, bg=BG)
        hdr.pack(fill="x", padx=18, pady=(14, 4))
        tk.Label(hdr, text="BINAURAL", bg=BG, fg="#5ac8fa",
                 font=("Segoe UI", 18, "bold")).pack(side="left")
        tk.Label(hdr, text=" BEATS", bg=BG, fg=TEXT,
                 font=("Segoe UI", 18)).pack(side="left")
        tk.Label(hdr, text="🎧 use headphones", bg=BG, fg=SUBTEXT,
                 font=("Segoe UI", 9)).pack(side="right")

        # -- knobs ---------------------------------------------------------
        panel = tk.Frame(root, bg=PANEL, padx=10, pady=12)
        panel.pack(padx=18, pady=6)

        self.k_carrier = Knob(panel, "Carrier", 40, 1000, 200, "Hz", log=True,
                              fmt="{:.1f}", color="#5ac8fa",
                              command=lambda v: self._param("carrier", v))
        self.k_beat = Knob(panel, "Beat", 0.5, 45, 10, "Hz", log=True,
                           fmt="{:.2f}", color="#bf5af2",
                           command=lambda v: self._param("beat", v))
        self.k_volume = Knob(panel, "Volume", 0, 100, 50, "%", fmt="{:.0f}",
                             color="#30d158",
                             command=lambda v: self._param("volume", v / 100))
        self.k_noise = Knob(panel, "Pink Noise", 0, 100, 0, "%", fmt="{:.0f}",
                            color="#ff9f0a",
                            command=lambda v: self._param("noise", v / 100))
        self.k_balance = Knob(panel, "Balance", -100, 100, 0, "L ⟷ R", fmt="{:+.0f}",
                              color="#ff6482",
                              command=lambda v: self._param("balance", v / 100))
        for i, k in enumerate((self.k_carrier, self.k_beat, self.k_volume,
                               self.k_noise, self.k_balance)):
            k.grid(row=0, column=i, padx=6)

        # -- readout -------------------------------------------------------
        self.readout = tk.Label(root, bg=BG, fg=TEXT, font=("Consolas", 11))
        self.readout.pack(pady=(8, 0))
        self.band = tk.Label(root, bg=BG, fg="#bf5af2", font=("Segoe UI", 10, "bold"))
        self.band.pack()

        # -- presets -------------------------------------------------------
        pf = tk.Frame(root, bg=BG)
        pf.pack(pady=(10, 4))
        tk.Label(pf, text="PRESETS", bg=BG, fg=SUBTEXT,
                 font=("Segoe UI", 8, "bold")).pack(side="left", padx=(0, 8))
        for name, c, b, desc in PRESETS:
            btn = self._button(pf, name, lambda c=c, b=b: self._preset(c, b),
                               bg="#262a33", width=7)
            btn.pack(side="left", padx=3)
            self._tooltip(btn, desc)

        # -- transport -----------------------------------------------------
        tf = tk.Frame(root, bg=BG)
        tf.pack(pady=(10, 4))
        self.play_btn = self._button(tf, "▶  PLAY", self._toggle, bg="#30d158",
                                     fg="#0b1a10", width=12, bold=True)
        self.play_btn.pack(side="left", padx=6)

        tk.Label(tf, text="Export", bg=BG, fg=SUBTEXT,
                 font=("Segoe UI", 9)).pack(side="left", padx=(18, 4))
        self.minutes = tk.Spinbox(tf, from_=1, to=180, width=4, justify="center",
                                  bg="#262a33", fg=TEXT, buttonbackground="#262a33",
                                  insertbackground=TEXT, relief="flat",
                                  font=("Segoe UI", 10))
        self.minutes.delete(0, "end")
        self.minutes.insert(0, "10")
        self.minutes.pack(side="left")
        tk.Label(tf, text="min", bg=BG, fg=SUBTEXT,
                 font=("Segoe UI", 9)).pack(side="left", padx=(4, 6))
        self.export_btn = self._button(tf, "💾  Save WAV", self._export,
                                       bg="#262a33", width=12)
        self.export_btn.pack(side="left")

        # -- status --------------------------------------------------------
        self.status = tk.Label(root, text="Drag knobs · Shift = fine · Double-click = type · Right-click = reset",
                               bg=BG, fg=SUBTEXT, font=("Segoe UI", 8))
        self.status.pack(pady=(6, 12))

        root.bind("<space>", self._space)
        self._exporting = False
        self._closing = False
        self._export_q = queue.Queue()
        self._update_readout()

    # -- helpers -----------------------------------------------------------
    def _button(self, parent, text, cmd, bg, fg=TEXT, width=10, bold=False):
        b = tk.Label(parent, text=text, bg=bg, fg=fg, width=width, pady=6,
                     font=("Segoe UI", 10, "bold" if bold else "normal"),
                     cursor="hand2")
        b._bg = bg
        b.bind("<Button-1>", lambda e: cmd())
        b.bind("<Enter>", lambda e: b.configure(bg=self._lighten(b._bg)))
        b.bind("<Leave>", lambda e: b.configure(bg=b._bg))
        return b

    @staticmethod
    def _lighten(hex_color, amt=24):
        r, g, b = (int(hex_color[i:i + 2], 16) for i in (1, 3, 5))
        return "#%02x%02x%02x" % tuple(min(255, x + amt) for x in (r, g, b))

    def _tooltip(self, widget, text):
        def show(_e):
            self.status.configure(text=text, fg=TEXT)

        def hide(_e):
            self.status.configure(
                text="Drag knobs · Shift = fine · Double-click = type · Right-click = reset",
                fg=SUBTEXT)
        widget.bind("<Enter>", lambda e: (show(e), widget.configure(bg=self._lighten(widget._bg))), add="")
        widget.bind("<Leave>", lambda e: (hide(e), widget.configure(bg=widget._bg)), add="")

    def _param(self, key, value):
        self.synth.set(key, value)
        self._update_readout()

    def _update_readout(self):
        c, b = self.k_carrier.value, self.k_beat.value
        self.readout.configure(
            text=f"L {c - b / 2:7.2f} Hz    ·    R {c + b / 2:7.2f} Hz    ·    Δ {b:.2f} Hz")
        self.band.configure(text=f"{band_name(b)} range")

    def _space(self, e):
        if isinstance(e.widget, (tk.Entry, tk.Spinbox)):
            return  # typing in the minutes box
        self._toggle()

    def _preset(self, carrier, beat):
        self.k_carrier.set(carrier)
        self.k_beat.set(beat)

    def _toggle(self):
        if self.engine.playing:
            self.engine.stop(self.root)
            self.play_btn._bg = "#30d158"
            self.play_btn.configure(text="▶  PLAY", bg="#30d158", fg="#0b1a10")
        else:
            try:
                self.engine.start()
            except Exception as e:  # noqa: BLE001
                messagebox.showerror("Audio error", f"Could not open audio output:\n\n{e}")
                return
            self.play_btn._bg = "#ff453a"
            self.play_btn.configure(text="■  STOP", bg="#ff453a", fg="#ffffff")

    # -- export ------------------------------------------------------------
    def _export(self):
        if self._exporting:
            return
        try:
            minutes = float(self.minutes.get())
            if minutes <= 0:
                raise ValueError
        except ValueError:
            messagebox.showerror("Export", "Enter a valid number of minutes.")
            return
        c, b = self.k_carrier.value, self.k_beat.value
        path = filedialog.asksaveasfilename(
            defaultextension=".wav", filetypes=[("WAV audio", "*.wav")],
            initialfile=f"binaural_{band_name(b).lower()}_{b:.1f}Hz_{c:.0f}Hz_{minutes:g}min.wav",
        )
        if not path:
            return

        params = {"carrier": c, "beat": b, "volume": self.k_volume.value / 100,
                  "noise": self.k_noise.value / 100, "balance": self.k_balance.value / 100}
        self._exporting = True
        self.export_btn.configure(text="Saving…")
        threading.Thread(target=self._render_file, args=(path, minutes, params),
                         daemon=True).start()
        self._poll_export()

    def _poll_export(self):
        """Runs on the Tk thread: applies messages from the export thread."""
        try:
            while True:
                kind, val = self._export_q.get_nowait()
                if kind == "pct":
                    self.export_btn.configure(text=f"Saving {val}%")
                else:
                    self._export_done(path=val[0], err=val[1])
                    return
        except queue.Empty:
            pass
        self.root.after(100, self._poll_export)

    def _render_file(self, path, minutes, params):
        try:
            sr = SAMPLE_RATE
            total = int(minutes * 60 * sr)
            fade = min(int(3 * sr), total // 4)
            s = Synth(sr, noise=self.synth.noise)
            s.target.update(params)
            s.cur.update(params)
            s.env = s.env_target = 1.0
            chunk = sr
            done = 0
            with wave.open(path, "wb") as w:
                w.setnchannels(2)
                w.setsampwidth(2)
                w.setframerate(sr)
                while done < total:
                    if self._closing:
                        raise RuntimeError("cancelled")
                    n = min(chunk, total - done)
                    block = s.render(n)
                    idx = np.arange(done, done + n)
                    g = np.ones(n, dtype=np.float32)
                    if fade:
                        g = np.minimum(g, idx / fade)
                        g = np.minimum(g, (total - idx) / fade)
                    block *= g[:, None]
                    w.writeframes((block * 32767).astype("<i2").tobytes())
                    done += n
                    pct = int(100 * done / total)
                    self._export_q.put(("pct", pct))
            self._export_q.put(("done", (path, None)))
        except Exception as e:  # noqa: BLE001
            if self._closing:
                try:
                    os.remove(path)  # don't leave a half-written file behind
                except OSError:
                    pass
            self._export_q.put(("done", (path, e)))

    def _export_done(self, path, err):
        self._exporting = False
        self.export_btn.configure(text="💾  Save WAV")
        if err:
            messagebox.showerror("Export failed", str(err))
        else:
            self.status.configure(text=f"Saved: {os.path.basename(path)}", fg="#30d158")

    def _on_close(self):
        self._closing = True
        self.engine.shutdown()
        self.root.destroy()


def main():
    if sys.platform == "win32":
        try:  # crisp text on high-DPI displays
            import ctypes
            ctypes.windll.shcore.SetProcessDpiAwareness(1)
        except Exception:  # noqa: BLE001
            pass
    root = tk.Tk()
    App(root)
    root.mainloop()


if __name__ == "__main__":
    main()
