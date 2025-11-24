"""Simple digital communication modem utilities (BPSK, AWGN channel)."""

from typing import List, Iterable
import numpy as np

def text_to_bits(text: str, encoding: str = "utf-8") -> np.ndarray:
    """Convert text to a numpy array of bits (0/1)."""
    b = text.encode(encoding)
    bits = np.unpackbits(np.frombuffer(b, dtype=np.uint8))
    return bits.astype(int)

def bits_to_text(bits: Iterable[int], encoding: str = "utf-8") -> str:
    """Convert a sequence of bits (0/1) back to text.

    Any trailing bits that don't form a full byte are discarded.
    """
    bits_arr = np.array(list(bits), dtype=np.uint8)
    # Truncate to multiple of 8
    n = (bits_arr.size // 8) * 8
    bits_arr = bits_arr[:n]
    bytes_arr = np.packbits(bits_arr)
    return bytes_arr.tobytes().decode(encoding, errors="ignore")

def bpsk_modulate(bits: Iterable[int], samples_per_symbol: int = 8) -> np.ndarray:
    """BPSK modulation with rectangular pulses.

    0 -> +1, 1 -> -1 (or vice versa, but consistent).
    Returned signal is oversampled by `samples_per_symbol`.
    """
    bits_arr = np.array(list(bits), dtype=int)
    symbols = 1 - 2 * bits_arr  # 0 -> 1, 1 -> -1
    signal = np.repeat(symbols, samples_per_symbol)
    return signal.astype(float)

def bpsk_demodulate(
    rx_signal: np.ndarray,
    samples_per_symbol: int = 8,
) -> np.ndarray:
    """Coherent BPSK demodulation via simple integrate-and-dump detector."""
    n_symbols = len(rx_signal) // samples_per_symbol
    rx_signal = rx_signal[: n_symbols * samples_per_symbol]
    reshaped = rx_signal.reshape(n_symbols, samples_per_symbol)
    decision_vals = reshaped.mean(axis=1)
    bits_hat = (decision_vals < 0).astype(int)
    return bits_hat

def awgn_channel(signal: np.ndarray, snr_db: float) -> np.ndarray:
    """Pass `signal` through an AWGN channel with the given SNR in dB."""
    signal = np.asarray(signal, dtype=float)
    power_signal = np.mean(signal ** 2)
    snr_linear = 10 ** (snr_db / 10)
    noise_power = power_signal / snr_linear
    noise = np.sqrt(noise_power) * np.random.randn(*signal.shape)
    return signal + noise
