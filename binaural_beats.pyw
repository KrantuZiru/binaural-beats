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
import json
import math
import queue
import threading
import wave
import tkinter as tk
from tkinter import messagebox, simpledialog, filedialog, ttk

__version__ = "1.0.1"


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
    if getattr(sys, "frozen", False):
        messagebox.showerror("Broken download",
                             "This copy is missing: " + ", ".join(missing)
                             + "\n\nPlease download the app again.")
        root.destroy()
        sys.exit(1)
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
# Look: the same orange-on-dark-grey scheme as BunnyBot and Burrow
# ----------------------------------------------------------------------------
BG = "#3f3f3f"          # window grey
FIELD = "#262626"       # readouts, entry fields
FG = "#f2f2f2"
DIM = "#b9b9b9"         # hint text
BTN = "#4d4d4d"         # button face
BTN_HOT = "#5e5e5e"
LIGHT = "#7a7a7a"       # bevel highlight
SHADOW = "#242424"      # bevel shadow
EDGE = "#151515"
ORANGE = "#ff9a1a"
SELECT = "#c85a00"
ACCENT = "#ffb04a"
GOOD = "#7fd684"
GRAD = ("#9a3600", "#ffa31a")   # title gradient, left to right

# The first version's look ("Old look"): near-black, with a colour for each knob
OLD_BG = "#14161b"
OLD_PANEL = "#1c1f26"
OLD_TRACK = "#2b2f39"
OLD_BTN = "#262a33"
OLD_TEXT = "#e6e8ee"
OLD_DIM = "#8a90a0"
OLD_BLUE, OLD_PURPLE, OLD_GREEN, OLD_ORANGE, OLD_PINK = "#5ac8fa", "#bf5af2", "#30d158", "#ff9f0a", "#ff6482"
OLD_RED = "#ff453a"


def blend(t):
    """Colour at t (0..1) along the title gradient."""
    a, b = (tuple(int(c[i:i + 2], 16) for i in (1, 3, 5)) for c in GRAD)
    return "#%02x%02x%02x" % tuple(round(x + (y - x) * t) for x, y in zip(a, b))


def ui_scale(widget):
    """1.0 at 100% display scaling, 1.5 at 150%..."""
    return max(1.0, widget.winfo_fpixels("1i") / 96.0)


SETTINGS_PATH = os.path.join(os.environ.get("APPDATA") or os.path.expanduser("~/.config"), "BinauralBeats",
                             "settings.json")
# Text uses these named fonts (size, bold), so switching the family changes every open window at once.
FONTS = {"BB8": (8, False), "BB9": (9, False), "BB10": (10, False), "BB10b": (10, True), "BB11b": (11, True),
         "BB14b": (14, True), "BB8b": (8, True), "BB9b": (9, True), "BB12b": (12, True), "BB18": (18, False),
         "BB18b": (18, True)}
SYSTEM_FONTS = ("TkDefaultFont", "TkTextFont", "TkMenuFont", "TkHeadingFont", "TkCaptionFont", "TkSmallCaptionFont",
                "TkIconFont", "TkTooltipFont")      # what widgets that don't name a font get


def use_font(root, modern):
    """Windows 9x's own MS Sans Serif, or Segoe UI when modern."""
    tcl = root.tk.call
    for name, (size, strong) in FONTS.items():
        family = "Segoe UI" if modern else "MS Sans Serif"
        verb = "configure" if name in root.tk.splitlist(tcl("font", "names")) else "create"
        tcl("font", verb, name, "-family", family, "-size", size, "-weight", "bold" if strong else "normal")
    for name in SYSTEM_FONTS:
        try:
            tcl("font", "configure", name, "-family", "Segoe UI" if modern else "MS Sans Serif")
        except tk.TclError:
            pass


def load_settings():
    try:
        with open(SETTINGS_PATH, encoding="utf-8") as f:
            s = json.load(f)
        return s if isinstance(s, dict) else {}
    except (OSError, ValueError):
        return {}


def save_settings(s):
    try:
        os.makedirs(os.path.dirname(SETTINGS_PATH), exist_ok=True)
        with open(SETTINGS_PATH, "w", encoding="utf-8") as f:
            json.dump(s, f, indent=2)
    except OSError:
        pass        # it just won't be remembered


def apply_theme(root, old=False):
    st = ttk.Style(root)
    st.theme_use("clam")        # the native Windows theme ignores colours
    st.configure(".", background=BG, foreground=FG, fieldbackground=FIELD, troughcolor=SHADOW,
                 bordercolor=EDGE, lightcolor=LIGHT, darkcolor=SHADOW, focuscolor=ORANGE,
                 selectbackground=SELECT, selectforeground="#ffffff", insertcolor=FG,
                 arrowcolor=FG, font="BB10")
    st.configure("TButton", background=BTN, padding=(8, 4))
    st.map("TButton", background=[("pressed", "#383838"), ("active", BTN_HOT)],
           lightcolor=[("pressed", SHADOW)], darkcolor=[("pressed", LIGHT)])
    st.configure("Play.TButton", background=ORANGE, foreground="#1c1c1c", lightcolor="#ffc56e",
                 darkcolor=SELECT, font="BB10b")
    st.map("Play.TButton", background=[("pressed", "#e07f00"), ("active", "#ffad42")],
           lightcolor=[("pressed", SELECT)], darkcolor=[("pressed", "#ffc56e")])
    st.configure("Stop.TButton", font="BB10b")
    st.configure("TSpinbox", background=BTN, lightcolor=FIELD, darkcolor=FIELD)
    st.map("TSpinbox", bordercolor=[("focus", ORANGE)], lightcolor=[("focus", ORANGE)],
           darkcolor=[("focus", ORANGE)])
    st.configure("TLabelframe", background=BG, bordercolor=EDGE, lightcolor=LIGHT,
                 darkcolor=SHADOW)
    st.configure("TLabelframe.Label", background=BG, foreground=ACCENT)
    st.configure("Dim.TLabel", foreground=DIM, font="BB9")
    st.configure("TCheckbutton", indicatorbackground=FIELD, indicatorforeground=ORANGE,
                 upperbordercolor=SHADOW, lowerbordercolor=LIGHT)
    st.map("TCheckbutton", background=[("active", BG)], indicatorbackground=[("pressed", BTN)])
    st.configure("Old.TCheckbutton", background=OLD_BG, foreground=OLD_DIM, indicatorbackground=OLD_BTN,
                 indicatorforeground=OLD_BLUE, upperbordercolor=OLD_TRACK, lowerbordercolor=OLD_TRACK, font="BB8")
    st.map("Old.TCheckbutton", background=[("active", OLD_BG)], foreground=[("active", OLD_TEXT)],
           indicatorbackground=[("pressed", OLD_TRACK)])

    root.option_clear()
    root.configure(bg=OLD_BG if old else BG)
    captions = (None, None) if old else ("#2b2b2b", SELECT)
    root.bind_class("Tk", "<Map>", lambda e: color_caption(e.widget, captions[0]))
    root.bind_class("Toplevel", "<Map>", lambda e: color_caption(e.widget, captions[1]))
    color_caption(root, captions[0])
    if old:
        return      # pop-ups keep Windows' own colours, as they did

    # classic Tk widgets (the type-a-value pop-up) read these
    for pattern, value in (("*background", BG), ("*foreground", FG),
                           ("*selectBackground", SELECT), ("*selectForeground", "#ffffff"),
                           ("*insertBackground", FG), ("*highlightBackground", BG),
                           ("*highlightColor", ORANGE), ("*activeBackground", SELECT),
                           ("*activeForeground", "#ffffff")):
        root.option_add(pattern, value, 60)
    root.option_add("*Entry.background", FIELD, 70)
    root.option_add("*Button.background", BTN, 70)


def color_caption(win, color):
    """Colour the real Windows title bar (Windows 11; older versions ignore it). None: Windows' own colours."""
    if sys.platform != "win32":
        return
    try:
        import ctypes
        from ctypes import wintypes
        user32, dwm = ctypes.windll.user32, ctypes.windll.dwmapi
        user32.GetParent.restype = wintypes.HWND
        user32.GetParent.argtypes = [wintypes.HWND]
        hwnd = user32.GetParent(win.winfo_id())
        if not hwnd:
            return
        for attr, c in ((35, color), (36, "#ffffff"), (34, EDGE)):  # caption, its text, border
            cr, cg, cb = (int((c or EDGE)[i:i + 2], 16) for i in (1, 3, 5))
            val = ctypes.c_uint(cr | (cg << 8) | (cb << 16) if color else 0xFFFFFFFF)
            dwm.DwmSetWindowAttribute(wintypes.HWND(hwnd), attr, ctypes.byref(val), 4)
    except Exception:  # noqa: BLE001
        pass


class TitleBar(tk.Canvas):
    """The orange gradient strip across the top."""

    def __init__(self, master, title, note):
        super().__init__(master, height=int(44 * ui_scale(master)), bg=GRAD[1],
                         highlightthickness=0, bd=0)
        self._title, self._note = title, note
        self.bind("<Configure>", self._paint)

    def _paint(self, e):
        w, h = e.width, e.height
        self.delete("all")
        row = " ".join(blend(i / max(1, w - 1)) for i in range(w))
        self._img = tk.PhotoImage(master=self, width=w, height=h)
        self._img.put("{" + row + "}", to=(0, 0, w, h))
        self.create_image(0, 0, anchor="nw", image=self._img)
        self.create_line(0, h - 1, w, h - 1, fill=EDGE)
        self.create_text(14, h // 2, anchor="w", text=self._title, fill="#ffffff",
                         font="BB14b")
        self.create_text(w - 14, h // 2, anchor="e", text=self._note, fill="#1c1c1c",
                         font="BB10b")


# ----------------------------------------------------------------------------
# Knob widget
# ----------------------------------------------------------------------------
class Knob(tk.Canvas):
    START_ANGLE = 225   # degrees (tk: counter-clockwise from 3 o'clock)
    SWEEP = 270
    BACK, CAPTION = BG, 20      # background; room for the name under the dial

    def __init__(self, master, label, vmin, vmax, value, unit="", log=False,
                 fmt="{:.1f}", command=None, size=128, centered=False):
        # scale with display DPI so the text (which Tk scales) still fits
        self.zoom = ui_scale(master)
        size = int(size * self.zoom)
        super().__init__(master, width=size, height=size + int(self.CAPTION * self.zoom), bg=self.BACK,
                         highlightthickness=0, cursor="sb_v_double_arrow")
        self.label, self.unit, self.fmt = label, unit, fmt
        self.vmin, self.vmax, self.log = vmin, vmax, log
        self.command, self.size = command, size
        self.origin = 0.5 if centered else 0.0   # where the lit arc starts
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
    def _arc(self, box, lo, hi, color, width):
        self.create_arc(*box, start=self.START_ANGLE - self.SWEEP * lo,
                        extent=-self.SWEEP * (hi - lo), style="arc", outline=color, width=width)

    def _draw(self):
        self.delete("all")
        s, k = self.size, self.zoom
        pad = 12 * k
        box = (pad, pad, s - pad, s - pad)
        c = s / 2

        self._arc(box, 0, 1, EDGE, 10 * k)
        self._arc(box, 0.002, 0.998, FIELD, 8 * k)
        # lit part: the title gradient, wrapped around the dial
        lo, hi = sorted((self.origin, self.p))
        steps = 30
        for i in reversed(range(steps)):    # each over the last, from lo, so no seams show
            end = min(hi, (i + 1) / steps)
            if i / steps < hi and end - lo > 0.0005:
                self._arc(box, lo, end, blend((i + 0.5) / steps), 8 * k)

        # bevelled cap: light from the top left
        rad = c - pad - 10 * k
        cap = (c - rad, c - rad, c + rad, c + rad)
        self.create_oval(*cap, fill=BTN, outline=EDGE, width=3 * k)
        self.create_arc(*cap, start=45, extent=180, style="arc", outline=LIGHT, width=1.5 * k)
        self.create_arc(*cap, start=225, extent=180, style="arc", outline=SHADOW, width=1.5 * k)

        ang = math.radians(self.START_ANGLE - self.SWEEP * self.p)
        dx, dy = math.cos(ang), -math.sin(ang)
        r0, r1 = rad - 10 * k, rad - 4 * k
        self.create_line(c + dx * r0, c + dy * r0, c + dx * r1, c + dy * r1,
                         fill=ORANGE, width=4 * k, capstyle="round")

        self.create_text(c, c - (4 * k if self.unit else 0), text=self.fmt.format(self.value),
                         fill=FG, font="BB11b")
        if self.unit:
            self.create_text(c, c + 12 * k, text=self.unit, fill=DIM, font="BB8")
        self.create_text(c, s + 6 * k, text=self.label, fill=FG, font="BB10")


class OldKnob(Knob):
    """The first version's knob: flat, lit in a colour of its own."""
    BACK, CAPTION = OLD_PANEL, 26

    def __init__(self, *args, color, **kw):
        self.color = color
        super().__init__(*args, **kw)

    def _draw(self):
        self.delete("all")
        s, k = self.size, self.zoom
        pad, c = 14 * k, s / 2
        box = (pad, pad, s - pad, s - pad)
        self._arc(box, 0, 1, OLD_TRACK, 8 * k)
        if self.p > 0.001:
            self._arc(box, 0, self.p, self.color, 8 * k)
        rad = c - pad - 14 * k
        self.create_oval(c - rad, c - rad, c + rad, c + rad, fill="#252932", outline="#323743", width=2 * k)
        ang = math.radians(self.START_ANGLE - self.SWEEP * self.p)
        dx, dy = math.cos(ang), -math.sin(ang)
        r0, r1 = rad - 22 * k, rad - 6 * k
        self.create_line(c + dx * r0, c + dy * r0, c + dx * r1, c + dy * r1, fill=self.color, width=3 * k,
                         capstyle="round")
        self.create_text(c, c + 4 * k, text=self.fmt.format(self.value), fill=OLD_TEXT, font="BB12b")
        if self.unit:
            self.create_text(c, c + 20 * k, text=self.unit, fill=OLD_DIM, font="BB8")
        self.create_text(c, s + 10 * k, text=self.label.upper(), fill=OLD_DIM, font="BB9b")


class OldButton(tk.Label):
    """The first version's flat button."""

    def __init__(self, master, text, command, bg=OLD_BTN, fg=OLD_TEXT, width=10, font="BB10"):
        super().__init__(master, text=text, bg=bg, fg=fg, width=width, pady=6, font=font, cursor="hand2")
        self.face = bg
        self.bind("<Button-1>", lambda e: command())
        self.bind("<Enter>", lambda e: self.configure(bg=self._lighter()))
        self.bind("<Leave>", lambda e: self.configure(bg=self.face))

    def _lighter(self):
        return "#%02x%02x%02x" % tuple(min(255, int(self.face[i:i + 2], 16) + 24) for i in (1, 3, 5))

    def show(self, text, bg, fg):
        self.face = bg
        self.configure(text=text, bg=bg, fg=fg)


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


OLD_HELP = "Drag knobs  ·  Shift = fine  ·  Double-click = type  ·  Right-click = reset"
HELP = "Drag a knob to turn it. Shift: fine. Double-click: type. Right-click: reset. Space: play."
MAX_MINUTES = 180


def resource(name):
    """A file that ships with the app: next to the script, or unpacked by the exe."""
    return os.path.join(getattr(sys, "_MEIPASS", os.path.dirname(os.path.abspath(__file__))), name)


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

        saved = load_settings()
        self.modern = tk.BooleanVar(root, value=bool(saved.get("segoe_font")))
        self.old = tk.BooleanVar(root, value=bool(saved.get("old_look")))
        use_font(root, self.modern.get())
        root.title("Binaural Beats")
        root.resizable(False, False)
        root.protocol("WM_DELETE_WINDOW", self._on_close)
        try:
            root.iconbitmap(default=resource("binaural_beats.ico"))
        except tk.TclError:
            pass    # no icon file next to the script, or not on Windows

        # clicking anywhere else leaves the minutes box, so space plays again
        root.bind("<Button-1>", lambda e: None if isinstance(e.widget, (tk.Entry, tk.Spinbox))
                  else root.focus_set())
        root.bind("<space>", self._space)
        self._exporting = False
        self._export_thread = None
        self._closing = False
        self._export_q = queue.Queue()
        self._build()

    def _build(self):
        """(Re)build the window in the chosen look. Knobs, minutes, sound and a running export carry over."""
        root, old = self.root, self.old.get()
        knobs = [k.value for k in self._knobs()] if hasattr(self, "k_carrier") else []
        minutes = self.minutes.get() if knobs else "10"
        for w in root.winfo_children():
            w.destroy()
        apply_theme(root, old)
        (self._build_old if old else self._build_me)()
        for k, v in zip(self._knobs(), knobs):
            k.set(v, notify=False)
        self.minutes.delete(0, "end")
        self.minutes.insert(0, minutes)
        if self._exporting:
            self.export_btn.configure(text="Saving…")
        self._show_playing()
        self._update_readout()
        # keep this size: a long file name in the status line must not stretch the window
        self._fit()

    def _knobs(self):
        return self.k_carrier, self.k_beat, self.k_volume, self.k_noise, self.k_balance

    def _build_old(self):
        """The first version's window."""
        root = self.root
        hdr = tk.Frame(root, bg=OLD_BG)
        hdr.pack(fill="x", padx=18, pady=(14, 4))
        tk.Label(hdr, text="BINAURAL", bg=OLD_BG, fg=OLD_BLUE, font="BB18b").pack(side="left")
        tk.Label(hdr, text=" BEATS", bg=OLD_BG, fg=OLD_TEXT, font="BB18").pack(side="left")
        tk.Label(hdr, text="🎧 use headphones", bg=OLD_BG, fg=OLD_DIM, font="BB9").pack(side="right")

        panel = tk.Frame(root, bg=OLD_PANEL, padx=10, pady=12)
        panel.pack(padx=18, pady=6)
        self.k_carrier = OldKnob(panel, "Carrier", 40, 1000, 200, "Hz", log=True, fmt="{:.1f}", color=OLD_BLUE,
                                 command=lambda v: self._param("carrier", v))
        self.k_beat = OldKnob(panel, "Beat", 0.5, 45, 10, "Hz", log=True, fmt="{:.2f}", color=OLD_PURPLE,
                              command=lambda v: self._param("beat", v))
        self.k_volume = OldKnob(panel, "Volume", 0, 100, 50, "%", fmt="{:.0f}", color=OLD_GREEN,
                                command=lambda v: self._param("volume", v / 100))
        self.k_noise = OldKnob(panel, "Pink noise", 0, 100, 0, "%", fmt="{:.0f}", color=OLD_ORANGE,
                               command=lambda v: self._param("noise", v / 100))
        self.k_balance = OldKnob(panel, "Balance", -100, 100, 0, "L ⟷ R", fmt="{:+.0f}", color=OLD_PINK,
                                 command=lambda v: self._param("balance", v / 100))
        for i, k in enumerate(self._knobs()):
            k.grid(row=0, column=i, padx=6)

        self.readout = tk.Label(root, bg=OLD_BG, fg=OLD_TEXT, font=("Consolas", 11))
        self.readout.pack(pady=(8, 0))
        self.band = tk.Label(root, bg=OLD_BG, fg=OLD_PURPLE, font="BB10b")
        self.band.pack()

        pf = tk.Frame(root, bg=OLD_BG)
        pf.pack(pady=(10, 4))
        tk.Label(pf, text="PRESETS", bg=OLD_BG, fg=OLD_DIM, font="BB8b").pack(side="left", padx=(0, 8))
        for name, c, b, desc in PRESETS:
            btn = OldButton(pf, name, lambda c=c, b=b: self._preset(c, b), width=7)
            btn.pack(side="left", padx=3)
            self._hint(btn, desc)

        tf = tk.Frame(root, bg=OLD_BG)
        tf.pack(pady=(10, 4))
        self.play_btn = OldButton(tf, "▶  PLAY", self._toggle, width=12, font="BB10b")
        self.play_btn.pack(side="left", padx=6)
        tk.Label(tf, text="Export", bg=OLD_BG, fg=OLD_DIM, font="BB9").pack(side="left", padx=(18, 4))
        self.minutes = tk.Spinbox(tf, from_=1, to=MAX_MINUTES, width=4, justify="center", bg=OLD_BTN, fg=OLD_TEXT,
                                  buttonbackground=OLD_BTN, insertbackground=OLD_TEXT, relief="flat", font="BB10")
        self.minutes.pack(side="left")
        tk.Label(tf, text="min", bg=OLD_BG, fg=OLD_DIM, font="BB9").pack(side="left", padx=(4, 6))
        self.export_btn = OldButton(tf, "💾  Save WAV", self._export, width=12)
        self.export_btn.pack(side="left")

        self.status = tk.Label(root, text=OLD_HELP, bg=OLD_BG, fg=OLD_DIM, font="BB8")
        self.status.pack(fill="x", padx=18, pady=(6, 4))
        looks = tk.Frame(root, bg=OLD_BG)
        looks.pack(pady=(0, 12))
        self._look_boxes(looks, "Old.TCheckbutton")

    def _look_boxes(self, parent, style="TCheckbutton"):
        for text, var, command in (("Old look", self.old, self._set_look), ("Newer font", self.modern, self._set_font)):
            ttk.Checkbutton(parent, text=text, variable=var, command=command, style=style,
                            takefocus=False).pack(side="left", padx=(10, 0))

    def _build_me(self):
        """The Windows ME look."""
        root = self.root
        TitleBar(root, "Binaural Beats", "Use headphones").pack(fill="x")
        body = ttk.Frame(root, padding=(14, 10, 14, 10))
        body.pack(fill="both", expand=True)

        # -- knobs ---------------------------------------------------------
        panel = ttk.Labelframe(body, text="Tuning", padding=(8, 6))
        panel.pack(fill="x")

        self.k_carrier = Knob(panel, "Carrier", 40, 1000, 200, "Hz", log=True, fmt="{:.1f}",
                              command=lambda v: self._param("carrier", v))
        self.k_beat = Knob(panel, "Beat", 0.5, 45, 10, "Hz", log=True, fmt="{:.2f}",
                           command=lambda v: self._param("beat", v))
        self.k_volume = Knob(panel, "Volume", 0, 100, 50, "%", fmt="{:.0f}",
                             command=lambda v: self._param("volume", v / 100))
        self.k_noise = Knob(panel, "Pink noise", 0, 100, 0, "%", fmt="{:.0f}",
                            command=lambda v: self._param("noise", v / 100))
        self.k_balance = Knob(panel, "Balance", -100, 100, 0, "L / R", fmt="{:+.0f}",
                              centered=True,
                              command=lambda v: self._param("balance", v / 100))
        for i, k in enumerate(self._knobs()):
            k.grid(row=0, column=i, padx=4)

        # -- readout -------------------------------------------------------
        screen = tk.Frame(body, bg=FIELD, relief="sunken", bd=2)
        screen.pack(fill="x", pady=(10, 0))
        self.readout = tk.Label(screen, bg=FIELD, fg=FG, font=("Consolas", 11))
        self.readout.pack(side="left", padx=10, pady=6)
        self.band = tk.Label(screen, bg=FIELD, fg=ORANGE, font="BB10b")
        self.band.pack(side="right", padx=10)

        # -- presets and export --------------------------------------------
        row = ttk.Frame(body)
        row.pack(fill="x", pady=(8, 0))
        pf = ttk.Labelframe(row, text="Presets", padding=(8, 6))
        pf.pack(side="left", fill="both", expand=True, padx=(0, 10))
        for name, c, b, desc in PRESETS:
            btn = self._button(pf, name, lambda c=c, b=b: self._preset(c, b), width=7)
            btn.pack(side="left", padx=2, expand=True)
            self._hint(btn, desc)

        ef = ttk.Labelframe(row, text="Export", padding=(8, 6))
        ef.pack(side="left", fill="y")
        self.minutes = ttk.Spinbox(ef, from_=1, to=MAX_MINUTES, width=4, justify="center",
                                   font="BB10")
        self.minutes.pack(side="left")
        ttk.Label(ef, text="min", style="Dim.TLabel").pack(side="left", padx=(4, 8))
        self.export_btn = self._button(ef, "Save WAV", self._export, width=11)
        self.export_btn.pack(side="left")

        self.play_btn = self._button(body, "▶  Play", self._toggle, style="Play.TButton")
        self.play_btn.pack(fill="x", pady=(10, 0), ipady=3)

        # -- status --------------------------------------------------------
        foot = ttk.Frame(body)
        foot.pack(fill="x", pady=(8, 0))
        looks = ttk.Frame(foot)
        looks.pack(side="right")
        self._look_boxes(looks)
        self.status = ttk.Label(foot, text=HELP, style="Dim.TLabel", anchor="center")
        self.status.pack(side="left", fill="x", expand=True)

    # -- helpers -----------------------------------------------------------
    @staticmethod
    def _button(parent, text, cmd, width=None, style="TButton"):
        # takefocus off: space always means play/stop, never "press the focused button"
        return ttk.Button(parent, text=text, command=cmd, width=width, style=style,
                          takefocus=False, cursor="hand2")

    def _fit(self):
        self.root.update_idletasks()
        self.root.geometry(f"{self.root.winfo_reqwidth()}x{self.root.winfo_reqheight()}")

    def _set_font(self):
        use_font(self.root, self.modern.get())
        save_settings({**load_settings(), "segoe_font": self.modern.get()})
        self._help()
        self._fit()

    def _set_look(self):
        save_settings({**load_settings(), "old_look": self.old.get()})
        self.root.after_idle(self._build)       # not from inside the checkbox that's about to go

    def _say(self, text, color=DIM, old_color=OLD_DIM):
        self.status.configure(text=text, foreground=old_color if self.old.get() else color)

    def _help(self):
        self._say(OLD_HELP if self.old.get() else HELP)

    def _hint(self, widget, text):
        widget.bind("<Enter>", lambda e: self._say(text, ACCENT, OLD_TEXT), add="+")
        widget.bind("<Leave>", lambda e: self._help(), add="+")

    def _show_playing(self):
        on = self.engine.playing
        if self.old.get():
            self.play_btn.show(*(("■  STOP", OLD_RED, "#ffffff") if on else ("▶  PLAY", OLD_GREEN, "#0b1a10")))
        else:
            self.play_btn.configure(text="■  Stop" if on else "▶  Play", style="Stop.TButton" if on else "Play.TButton")

    def _param(self, key, value):
        self.synth.set(key, value)
        self._update_readout()

    def _update_readout(self):
        c, b = self.k_carrier.value, self.k_beat.value
        self.readout.configure(
            text=f"L {c - b / 2:7.2f} Hz    ·    R {c + b / 2:7.2f} Hz    ·    Δ {b:.2f} Hz")
        self.band.configure(text=f"{band_name(b)} range")

    def _space(self, e):
        if isinstance(e.widget, (tk.Entry, tk.Spinbox)):      # ttk's Spinbox is one too
            return  # typing in the minutes box
        self._toggle()

    def _preset(self, carrier, beat):
        self.k_carrier.set(carrier)
        self.k_beat.set(beat)

    def _toggle(self):
        if self.engine.playing:
            self.engine.stop(self.root)
        else:
            try:
                self.engine.start()
            except Exception as e:  # noqa: BLE001
                messagebox.showerror("Audio error", f"Could not open audio output:\n\n{e}")
                return
        self._show_playing()

    # -- export ------------------------------------------------------------
    def _export(self):
        if self._exporting:
            return
        try:
            minutes = float(self.minutes.get())
            if not 0 < minutes <= MAX_MINUTES:
                raise ValueError
        except ValueError:
            messagebox.showerror("Export", f"Enter a number of minutes, up to {MAX_MINUTES}.")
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
        self._export_thread = threading.Thread(
            target=self._render_file, args=(path, minutes, params), daemon=True)
        self._export_thread.start()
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
        self.export_btn.configure(text="💾  Save WAV" if self.old.get() else "Save WAV")
        if err:
            messagebox.showerror("Export failed", str(err))
        else:
            self._say(f"Saved: {os.path.basename(path)}", GOOD, OLD_GREEN)

    def _on_close(self):
        self._closing = True
        if self._export_thread:
            self._export_thread.join(5)     # let it delete the half-written file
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
    app = App(root)
    if "--selftest" in sys.argv:    # the release build checks that the exe really starts
        for look in (not app.old.get(), app.old.get()):
            app.old.set(look)
            app._build()
            root.update()
        app.synth.env_target = 1.0
        ok = float(np.abs(app.synth.render(SAMPLE_RATE)).max()) > 0.05
        sd.query_hostapis()
        app._on_close()
        sys.exit(0 if ok else 1)
    root.mainloop()


if __name__ == "__main__":
    main()
