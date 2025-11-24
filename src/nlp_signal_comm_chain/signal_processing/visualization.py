"""Basic visualization helpers for signals."""

from typing import Optional
import numpy as np
import matplotlib.pyplot as plt
from scipy import signal as sp_signal

def plot_waveform(signal: np.ndarray, title: str = "Waveform", show: bool = True, save_path: Optional[str] = None):
    t = np.arange(len(signal))
    plt.figure()
    plt.plot(t, signal)
    plt.xlabel("Sample")
    plt.ylabel("Amplitude")
    plt.title(title)
    plt.grid(True)
    if save_path:
        plt.savefig(save_path, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close()

def plot_spectrogram(
    signal: np.ndarray,
    fs: float,
    title: str = "Spectrogram",
    show: bool = True,
    save_path: Optional[str] = None,
):
    f, t, Sxx = sp_signal.spectrogram(signal, fs=fs)
    plt.figure()
    plt.pcolormesh(t, f, 10 * np.log10(Sxx + 1e-12), shading="gouraud")
    plt.ylabel("Frequency [Hz]")
    plt.xlabel("Time [sec]")
    plt.title(title)
    plt.colorbar(label="Power/Frequency (dB/Hz)")
    if save_path:
        plt.savefig(save_path, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close()
