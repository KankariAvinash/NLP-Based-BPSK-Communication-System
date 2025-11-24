"""Demo script that ties together signal processing, NLP, and LLM hooks."""

from __future__ import annotations

import os
import random
from pathlib import Path
from typing import Dict, Any, List
import numpy as np

from .config import signal_cfg, exp_cfg
from .signal_processing import (
    text_to_bits,
    bits_to_text,
    bpsk_modulate,
    bpsk_demodulate,
    awgn_channel,
    compute_snr_db,
    bit_error_rate,
    plot_waveform,
    plot_spectrogram,
)
from .nlp import clean_text, build_tfidf_features, rule_based_sentiment
from .integration import DummyLLMClient,RealLLMClient

ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = ROOT / "data" / "sample_messages.txt"
PLOTS_DIR = ROOT / "plots"

def load_messages(n: int) -> List[str]:
    with open(DATA_PATH, "r", encoding="utf-8") as f:
        lines = [line.strip() for line in f.readlines() if line.strip()]
    if n >= len(lines):
        return lines
    return random.sample(lines, n)

def run_experiment():
    random.seed(exp_cfg.random_seed)
    np.random.seed(exp_cfg.random_seed)

    messages = load_messages(exp_cfg.n_messages)

    print("=" * 80)
    print("NLP + Signal Processing in a Communication Chain")
    print("=" * 80)
    print(f"Loaded {len(messages)} messages from {DATA_PATH}")
    print()

    # NLP: cleaned corpus for TF-IDF
    cleaned_corpus = [clean_text(m) for m in messages]
    vectorizer, X = build_tfidf_features(cleaned_corpus)
    print(f"TF-IDF feature matrix shape: {X.shape}")
    print()

    results: List[Dict[str, Any]] = []

    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    for idx, msg in enumerate(messages):
        print(f"--- Message {idx+1} ---")
        print(f"Original: {msg}")

        cleaned = cleaned_corpus[idx]
        sentiment = rule_based_sentiment(msg)

        # Communication chain
        bits_tx = text_to_bits(msg)
        tx_signal = bpsk_modulate(bits_tx, samples_per_symbol=signal_cfg.samples_per_symbol)
        rx_signal = awgn_channel(tx_signal, snr_db=signal_cfg.default_snr_db)
        bits_rx = bpsk_demodulate(rx_signal, samples_per_symbol=signal_cfg.samples_per_symbol)
        msg_hat = bits_to_text(bits_rx)

        snr_db = compute_snr_db(tx_signal, rx_signal)
        ber = bit_error_rate(bits_tx, bits_rx)

        print(f"Cleaned:  {cleaned}")
        print(f"Decoded:  {msg_hat}")
        print(f"SNR (dB): {snr_db:.2f}")
        print(f"BER:      {ber:.3e}")
        print(f"Sentiment score (rule-based): {sentiment:.3f}")
        print()

        # Save plots for first example message
        if idx == 0:
            plot_waveform(
                tx_signal,
                title="Transmitted BPSK waveform (example)",
                show=False,
                save_path=str(PLOTS_DIR / "tx_waveform.png"),
            )
            plot_waveform(
                rx_signal,
                title="Received BPSK waveform with AWGN (example)",
                show=False,
                save_path=str(PLOTS_DIR / "rx_waveform.png"),
            )
            plot_spectrogram(
                rx_signal,
                fs=signal_cfg.fs,
                title="Spectrogram of received signal (example)",
                show=False,
                save_path=str(PLOTS_DIR / "rx_spectrogram.png"),
            )

        results.append(
            {
                "index": idx,
                "original": msg,
                "decoded": msg_hat,
                "cleaned": cleaned,
                "snr_db": float(snr_db),
                "ber": float(ber),
                "sentiment": float(sentiment),
            }
        )

    # Basic summary
    avg_snr = sum(r["snr_db"] for r in results) / len(results)
    avg_ber = sum(r["ber"] for r in results) / len(results)
    avg_sentiment = sum(r["sentiment"] for r in results) / len(results)

    print("=" * 80)
    print("Summary statistics")
    print("=" * 80)
    print(f"Average SNR (dB):       {avg_snr:.2f}")
    print(f"Average BER:            {avg_ber:.3e}")
    print(f"Average sentiment score: {avg_sentiment:.3f}")
    print()

    # LLM hooks (dummy)
    # LLM hooks (dummy or real)
    use_real_llm = False  # keep False for now

    if use_real_llm:
        llm = RealLLMClient()
        print("Using RealLLMClient (placeholder, future LLM integration).")
    else:
        llm = DummyLLMClient()
        print("Using DummyLLMClient (no external API calls).")
    llm_summary = llm.summarize_session(
        [r["original"] for r in results],
        results,
    )
    print("=" * 80)
    print("LLM-style session summary")
    print("=" * 80)
    print(llm_summary)
    print()

    # Example anomaly classification on worst BER
    worst = max(results, key=lambda r: r["ber"])
    anomaly_expl = llm.classify_anomaly(worst["original"], worst)
    print("=" * 80)
    print("LLM-style anomaly classification for worst BER message")
    print("=" * 80)
    print(f"Message: {worst['original']}")
    print(anomaly_expl)
    print()

if __name__ == "__main__":
    run_experiment()
