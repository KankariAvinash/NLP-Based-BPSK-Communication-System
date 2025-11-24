"""Signal-related metrics: SNR, BER, etc."""

from typing import Iterable
import numpy as np

def compute_snr_db(signal: np.ndarray, noisy_signal: np.ndarray) -> float:
    """Compute SNR in dB given clean and noisy signals."""
    signal = np.asarray(signal, dtype=float)
    noisy_signal = np.asarray(noisy_signal, dtype=float)
    noise = noisy_signal - signal
    power_signal = np.mean(signal ** 2)
    power_noise = np.mean(noise ** 2) if np.any(noise) else 1e-12
    snr_linear = power_signal / power_noise
    return 10 * np.log10(snr_linear + 1e-12)

def bit_error_rate(bits_tx: Iterable[int], bits_rx: Iterable[int]) -> float:
    """Compute bit error rate between transmitted and received bits."""
    b_tx = np.array(list(bits_tx), dtype=int)
    b_rx = np.array(list(bits_rx), dtype=int)
    n = min(b_tx.size, b_rx.size)
    if n == 0:
        return 0.0
    errors = np.sum(b_tx[:n] != b_rx[:n])
    return errors / n
