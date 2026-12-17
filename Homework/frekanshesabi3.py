import numpy as np
import sounddevice as sd
from scipy.io import wavfile
import tkinter as tk
from tkinter import messagebox
import matplotlib.pyplot as plt

# Signal Settings
FS = 44100  
DURATION = 0.05  # 50ms
t = np.linspace(0, DURATION, int(FS * DURATION), endpoint=False)

# Frequency Matrix (5 Low x 6 High) - Turkish Alphabet Mapping
LOW_FREQS = [697, 770, 852, 941, 1050] 
HIGH_FREQS = [1209, 1336, 1477, 1633, 1750, 1850]
ALPHABET = "ABCÇDEFGĞHIİJKLMNOÖPRSŞTUÜVYZ "

CHAR_MAP = {}
for i, char in enumerate(ALPHABET):
    row, col = divmod(i, 6)
    CHAR_MAP[char] = (LOW_FREQS[row], HIGH_FREQS[col])

class DTMFApp:
    def __init__(self, root):
        self.root = root
        self.root.title("COE216 - DTMF Keyboard (Group 8)")
        self.recorded_audio = None
        
        # Display Area
        tk.Label(root, text="Message to Encode:", font=("Arial", 12, "bold")).pack(pady=10)
        self.entry = tk.Entry(root, font=("Arial", 16), width=40, justify='center')
        self.entry.pack(pady=5, padx=20)
        
        # Keypad Grid (Sizin görseldeki 5x6 düzen)
        btn_frame = tk.Frame(root)
        btn_frame.pack(pady=10)
        for i, char in enumerate(ALPHABET):
            display_text = char if char != " " else "SPACE"
            btn = tk.Button(btn_frame, text=display_text, width=8, height=2,
                            command=lambda c=char: self.add_char(c))
            btn.grid(row=i//6, column=i%6, padx=2, pady=2)

        # Edit Buttons (Kırmızı ve Siyah butonlar)
        edit_frame = tk.Frame(root)
        edit_frame.pack(pady=5)
        tk.Button(edit_frame, text="DELETE LAST", bg="#f44336", fg="white", font=("bold"), 
                  command=self.delete_last).pack(side="left", padx=5)
        tk.Button(edit_frame, text="CLEAR ALL", bg="#333333", fg="white", font=("bold"), 
                  command=self.clear_all).pack(side="left", padx=5)

        # Action Buttons (Mavi, Yeşil, Turuncu butonlar)
        action_frame = tk.Frame(root)
        action_frame.pack(pady=20)
        tk.Button(action_frame, text="PLAY & GENERATE", bg="#2196F3", fg="white", font=("bold"), 
                  command=self.generate).pack(side="left", padx=5)
        tk.Button(action_frame, text="SAVE TO WAV", bg="#4CAF50", fg="white", font=("bold"), 
                  command=self.save).pack(side="left", padx=5)
        tk.Button(action_frame, text="LISTEN SAVED", bg="#FF9800", font=("bold"), 
                  command=self.listen).pack(side="left", padx=5)

    def add_char(self, c):
        self.entry.insert(tk.END, c)
        if c in CHAR_MAP:
            f1, f2 = CHAR_MAP[c]
            tone = np.sin(2*np.pi*f1*t) + np.sin(2*np.pi*f2*t)
            sd.play(tone, FS)

    def delete_last(self):
        val = self.entry.get()
        self.entry.delete(0, tk.END)
        self.entry.insert(0, val[:-1])

    def clear_all(self):
        self.entry.delete(0, tk.END)
        self.recorded_audio = None

    def generate(self):
        text = self.entry.get().upper()
        if not text: return
        
        full_sig = []
        for char in text:
            if char in CHAR_MAP:
                f1, f2 = CHAR_MAP[char]
                tone = np.sin(2*np.pi*f1*t) + np.sin(2*np.pi*f2*t)
                full_sig.extend([tone, np.zeros(int(FS*0.01))])
        
        if full_sig:
            self.recorded_audio = np.concatenate(full_sig)
            sd.play(self.recorded_audio, FS)
            self.plot_signal(text[0]) # İlk karakterin grafiğini çizdir

    def plot_signal(self, char):
        if char not in CHAR_MAP: return
        f1, f2 = CHAR_MAP[char]
        tone = np.sin(2*np.pi*f1*t) + np.sin(2*np.pi*f2*t)
        
        # FFT
        fft_data = np.abs(np.fft.rfft(tone))
        freqs = np.fft.rfftfreq(len(tone), 1/FS)

        plt.figure("Signal Analysis - Group 8", figsize=(10, 6))
        plt.subplot(2,1,1); plt.plot(t[:400]*1000, tone[:400]); plt.title(f"Time Domain: '{char}'")
        plt.grid(True); plt.ylabel("Amplitude"); plt.xlabel("Time (ms)")
        
        plt.subplot(2,1,2); plt.plot(freqs, fft_data); plt.title("Frequency Domain (FFT)")
        plt.grid(True); plt.xlim(500, 2000); plt.ylabel("Magnitude"); plt.xlabel("Frequency (Hz)")
        plt.tight_layout(); plt.show()

    def save(self):
        if self.recorded_audio is not None:
            wavfile.write("odev_kayit.wav", FS, (self.recorded_audio * 32767 / 2).astype(np.int16))
            messagebox.showinfo("Success", "Saved!")

    def listen(self):
        try:
            fs, data = wavfile.read("odev_kayit.wav")
            sd.play(data, fs)
        except: messagebox.showerror("Error", "File not found!")

if __name__ == "__main__":
    root = tk.Tk()
    app = DTMFApp(root)
    root.mainloop()