"""LLM integration hooks.

This module is designed so that you can drop in actual LLM calls
(OpenAI, local models, etc.) without touching the rest of the code.

By default, it uses a DummyLLMClient that just returns placeholder text.
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Any, Dict, List


@dataclass
class LLMClient:
    """Interface for an LLM client.

    Implement these methods for your concrete backend.
    """

    def summarize_session(self, messages: List[str], metrics: List[Dict[str, Any]]) -> str:
        raise NotImplementedError

    def classify_anomaly(self, message: str, metrics: Dict[str, Any]) -> str:
        raise NotImplementedError


@dataclass
class DummyLLMClient(LLMClient):
    """A dummy client that simulates LLM behavior without external calls."""

    def summarize_session(self, messages: List[str], metrics: List[Dict[str, Any]]) -> str:
        n = len(messages)
        avg_ber = sum(m.get("ber", 0.0) for m in metrics) / n if n else 0.0
        avg_snr = sum(m.get("snr_db", 0.0) for m in metrics) / n if n else 0.0
        return (
            f"This is a mock summary of {n} messages. "
            f"Average BER is approximately {avg_ber:.3e}, "
            f"and average SNR is about {avg_snr:.2f} dB. "
            "Replace DummyLLMClient with a real LLM backend to get "
            "more insightful, natural-language summaries."
        )

    def classify_anomaly(self, message: str, metrics: Dict[str, Any]) -> str:
        ber = metrics.get("ber", 0.0)
        snr = metrics.get("snr_db", 0.0)
        if ber > 0.05 or snr < 3.0:
            return (
                "Likely anomalous or degraded communication: high BER or low SNR detected. "
                "In a real LLM integration, you might classify the root cause and suggest remedies."
            )
        return (
            "Communication quality appears acceptable based on BER and SNR. "
            "A real LLM could still classify nuanced user experience issues here."
        )
