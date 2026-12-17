import tkinter as tk
from tkinter import ttk, messagebox

import numpy as np
import sounddevice as sd

from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg


DTMF_TABLE = {
    # row: 697 Hz
    "1": (697, 1209), "2": (697, 1336), "3": (697, 1477), "A": (697, 1633),
    # row: 770 Hz
    "4": (770, 1209), "5": (770, 1336), "6": (770, 1477), "B": (770, 1633),
    # row: 852 Hz
    "7": (852, 1209), "8": (852, 1336), "9": (852, 1477), "C": (852, 1633),
    # row: 941 Hz
    "*": (941, 1209), "0": (941, 1336), "#": (941, 1477), "D": (941, 1633),
}

KEYPAD_LAYOUT = [
    ["1", "2", "3", "A"],
    ["4", "5", "6", "B"],
    ["7", "8", "9", "C"],
    ["*", "0", "#", "D"],
]


def generate_dtmf(f_low: float, f_high: float, fs: int, duration: float) -> tuple[np.ndarray, np.ndarray]:
    """
    Returns:
        t: time vector (seconds)
        x: dtmf signal (float32, normalized)
    """
    n = int(fs * duration)
    t = np.arange(n) / fs

    x = np.sin(2 * np.pi * f_low * t) + np.sin(2 * np.pi * f_high * t)

    # Normalize / scale to avoid clipping
    x = x / np.max(np.abs(x))
    x = 0.5 * x  # extra headroom

    return t, x.astype(np.float32)


class DTMFApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("DTMF Signal Synthesizer (Tkinter)")
        self.geometry("1000x650")
        self.minsize(900, 600)

        # Audio settings
        self.fs = tk.IntVar(value=8000)
        self.duration = tk.DoubleVar(value=0.30)

        # Plot streaming state
        self._anim_after_id = None
        self._current_t = None
        self._current_x = None
        self._reveal_idx = 0
        self._chunk = 120  # samples per UI update (controls animation smoothness)

        # FFT toggle
        self.show_fft = tk.BooleanVar(value=True)

        self._build_ui()
        self._init_plots()

    def _build_ui(self):
        # Top controls
        top = ttk.Frame(self, padding=10)
        top.pack(side=tk.TOP, fill=tk.X)

        ttk.Label(top, text="Sampling Frequency (fs):").pack(side=tk.LEFT)
        fs_combo = ttk.Combobox(top, textvariable=self.fs, width=10, state="readonly",
                                values=[8000, 11025, 16000, 22050, 44100])
        fs_combo.pack(side=tk.LEFT, padx=(6, 18))

        ttk.Label(top, text="Duration (s):").pack(side=tk.LEFT)
        dur_combo = ttk.Combobox(top, textvariable=self.duration, width=10, state="readonly",
                                 values=[0.20, 0.25, 0.30, 0.35, 0.40, 0.50])
        dur_combo.pack(side=tk.LEFT, padx=(6, 18))

        ttk.Checkbutton(top, text="Show FFT (Bonus)", variable=self.show_fft,
                        command=self._refresh_fft_visibility).pack(side=tk.LEFT)

        ttk.Button(top, text="Stop", command=self.stop_all).pack(side=tk.RIGHT)

        # Main layout
        main = ttk.Frame(self, padding=(10, 0, 10, 10))
        main.pack(side=tk.TOP, fill=tk.BOTH, expand=True)

        # Left: keypad
        left = ttk.Frame(main)
        left.pack(side=tk.LEFT, fill=tk.Y, padx=(0, 10))

        ttk.Label(left, text="Keypad", font=("Segoe UI", 14, "bold")).pack(pady=(0, 10))

        keypad = ttk.Frame(left)
        keypad.pack()

        for r in range(4):
            for c in range(4):
                k = KEYPAD_LAYOUT[r][c]
                btn = ttk.Button(
                    keypad,
                    text=k,
                    width=6,
                    command=lambda key=k: self.on_keypress(key)
                )
                btn.grid(row=r, column=c, padx=6, pady=6, ipadx=6, ipady=10)

        info = ttk.LabelFrame(left, text="Current Key Info", padding=10)
        info.pack(fill=tk.X, pady=(12, 0))

        self.key_label = ttk.Label(info, text="Key: -", font=("Segoe UI", 11, "bold"))
        self.key_label.pack(anchor="w")

        self.freq_label = ttk.Label(info, text="f_low / f_high: -", font=("Segoe UI", 11))
        self.freq_label.pack(anchor="w", pady=(6, 0))

        # Right: plots
        right = ttk.Frame(main)
        right.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        ttk.Label(right, text="Signal Visualization", font=("Segoe UI", 14, "bold")).pack(anchor="w", pady=(0, 8))

        self.plot_container = ttk.Frame(right)
        self.plot_container.pack(fill=tk.BOTH, expand=True)

    def _init_plots(self):
        # Time-domain figure
        self.fig_time = Figure(figsize=(6, 3.2), dpi=100)
        self.ax_time = self.fig_time.add_subplot(111)
        self.ax_time.set_title("Time Domain (DTMF Signal)")
        self.ax_time.set_xlabel("Time (s)")
        self.ax_time.set_ylabel("Amplitude")
        self.ax_time.grid(True)

        (self.line_time,) = self.ax_time.plot([], [], linewidth=1)

        self.canvas_time = FigureCanvasTkAgg(self.fig_time, master=self.plot_container)
        self.canvas_time.get_tk_widget().pack(fill=tk.BOTH, expand=True)

        # FFT figure (optional)
        self.fig_fft = Figure(figsize=(6, 2.6), dpi=100)
        self.ax_fft = self.fig_fft.add_subplot(111)
        self.ax_fft.set_title("Frequency Domain (FFT)")
        self.ax_fft.set_xlabel("Frequency (Hz)")
        self.ax_fft.set_ylabel("|X(f)|")
        self.ax_fft.grid(True)

        (self.line_fft,) = self.ax_fft.plot([], [], linewidth=1)

        self.canvas_fft = FigureCanvasTkAgg(self.fig_fft, master=self.plot_container)
        self.canvas_fft.get_tk_widget().pack(fill=tk.BOTH, expand=True)

        self._refresh_fft_visibility()
        self._set_empty_plots()

    def _refresh_fft_visibility(self):
        # Show/hide FFT canvas
        w = self.canvas_fft.get_tk_widget()
        if self.show_fft.get():
            w.pack(fill=tk.BOTH, expand=True)
        else:
            w.pack_forget()

    def _set_empty_plots(self):
        # Clear lines
        self.line_time.set_data([], [])
        self.ax_time.relim()
        self.ax_time.autoscale_view()
        self.canvas_time.draw_idle()

        self.line_fft.set_data([], [])
        self.ax_fft.relim()
        self.ax_fft.autoscale_view()
        self.canvas_fft.draw_idle()

    def on_keypress(self, key: str):
        if key not in DTMF_TABLE:
            return

        f_low, f_high = DTMF_TABLE[key]
        fs = int(self.fs.get())
        duration = float(self.duration.get())

        # Update labels
        self.key_label.config(text=f"Key: {key}")
        self.freq_label.config(text=f"f_low / f_high: {f_low} Hz + {f_high} Hz")

        # Stop any previous playback/animation
        self.stop_all()

        # Generate signal
        t, x = generate_dtmf(f_low, f_high, fs=fs, duration=duration)
        self._current_t = t
        self._current_x = x
        self._reveal_idx = 0

        # Prepare time plot axes (nice view)
        # Show full duration on x-axis; y-axis fixed to [-1, 1] for consistency
        self.ax_time.set_xlim(0, duration)
        self.ax_time.set_ylim(-1.05, 1.05)

        self.line_time.set_data([], [])
        self.canvas_time.draw_idle()

        # Play audio (non-blocking)
        try:
            sd.play(x, fs, blocking=False)
        except Exception as e:
            messagebox.showerror("Audio Error", f"Could not play audio.\n\n{e}")
            return

        # Start animated reveal for "real-time" plot
        self._schedule_next_chunk()

        # Update FFT (optional)
        if self.show_fft.get():
            self._update_fft(x, fs, f_low, f_high)

    def _update_fft(self, x: np.ndarray, fs: int, f_low: float, f_high: float):
        # FFT
        n = len(x)
        X = np.fft.rfft(x)
        freqs = np.fft.rfftfreq(n, d=1.0 / fs)
        mag = np.abs(X)

        # Focus around DTMF band
        self.ax_fft.set_xlim(0, 2000)
        # Autoscale y (robust)
        ymax = float(np.max(mag)) if np.max(mag) > 0 else 1.0
        self.ax_fft.set_ylim(0, ymax * 1.05)

        self.line_fft.set_data(freqs, mag)

        # Draw reference lines for expected peaks (optional visual cue)
        # (Keep it simple: just annotate title with expected freqs)
        self.ax_fft.set_title(f"Frequency Domain (FFT) — expected peaks: {f_low} Hz & {f_high} Hz")

        self.canvas_fft.draw_idle()

    def _schedule_next_chunk(self):
        if self._current_t is None or self._current_x is None:
            return

        n = len(self._current_x)
        if self._reveal_idx >= n:
            return

        # Reveal next chunk
        next_idx = min(self._reveal_idx + self._chunk, n)
        self.line_time.set_data(self._current_t[:next_idx], self._current_x[:next_idx])
        self.canvas_time.draw_idle()
        self._reveal_idx = next_idx

        # Schedule based on chunk duration in ms
        delay_ms = int((self._chunk / int(self.fs.get())) * 1000)
        delay_ms = max(delay_ms, 5)

        self._anim_after_id = self.after(delay_ms, self._schedule_next_chunk)

    def stop_all(self):
        # Stop audio
        try:
            sd.stop()
        except Exception:
            pass

        # Stop animation callback
        if self._anim_after_id is not None:
            try:
                self.after_cancel(self._anim_after_id)
            except Exception:
                pass
            self._anim_after_id = None

        # Reset current signal
        self._current_t = None
        self._current_x = None
        self._reveal_idx = 0

    def on_close(self):
        self.stop_all()
        self.destroy()


if __name__ == "__main__":
    app = DTMFApp()
    app.protocol("WM_DELETE_WINDOW", app.on_close)
    app.mainloop()