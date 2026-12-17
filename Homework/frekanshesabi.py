import numpy as np
import matplotlib.pyplot as plt

# Parametreler
f0 = 59  # Hesapladığımız temel frekans
f1, f2, f3 = f0, f0 / 2, 10 * f0
fs = 8000  # Nyquist: fs > 2 * f3 (2 * 590 = 1180)
duration = 3 / min(f1, f2, f3) # En düşük frekansa göre 3 periyotluk süre

t = np.linspace(0, duration, int(fs * duration))

# Sinyaller
s1 = np.sin(2 * np.pi * f1 * t)
s2 = np.sin(2 * np.pi * f2 * t)
s3 = np.sin(2 * np.pi * f3 * t)
s_sum = s1 + s2 + s3

# Görselleştirme
fig, axs = plt.subplots(4, 1, figsize=(10, 12))

signals = [s1, s2, s3, s_sum]
titles = [f'f1 = {f1}Hz', f'f2 = {f2}Hz', f'f3 = {f3}Hz', 'Toplam Sinyal']

for i in range(4):
    axs[i].plot(t, signals[i])
    axs[i].set_title(titles[i])
    axs[i].set_xlim(0, 3/f1 if i < 3 else duration) # Periyot ayarı
    axs[i].grid(True)

plt.tight_layout()
plt.show()