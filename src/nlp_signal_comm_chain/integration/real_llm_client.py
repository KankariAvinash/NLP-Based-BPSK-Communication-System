from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List

from .llm_hooks import LLMClient


@dataclass
class RealLLMClient(LLMClient):
    """
    Placeholder 'real' LLM client.

    This class is here to show how you would integrate an actual LLM provider
    (OpenAI, local model, etc.). Right now it just returns structured messages
    explaining what would happen.

    You can later replace the body of these methods with real API calls.
    """

    backend_name: str = "future-llm-backend"

    def summarize_session(self, messages: List[str], metrics: List[Dict[str, Any]]) -> str:
        n = len(messages)
        avg_ber = sum(m.get("ber", 0.0) for m in metrics) / n if n else 0.0
        avg_snr = sum(m.get("snr_db", 0.0) for m in metrics) / n if n else 0.0

        return (
            f"[RealLLMClient placeholder using backend='{self.backend_name}']\n"
            f"This is where a real LLM would summarize {n} messages, "
            f"taking into account SNR, BER and sentiment.\n"
            f"For example, with average BER={avg_ber:.3e} and SNR={avg_snr:.2f} dB, "
            "the model could describe overall communication quality, user experience, "
            "and any notable trends.\n"
            "To make this 'real', replace this method with an API call to your LLM provider."
        )

    def classify_anomaly(self, message: str, metrics: Dict[str, Any]) -> str:
        ber = metrics.get("ber", 0.0)
        snr = metrics.get("snr_db", 0.0)
        sentiment = metrics.get("sentiment", 0.0)

        return (
            f"[RealLLMClient placeholder using backend='{self.backend_name}']\n"
            "A real LLM would read the message and metrics below and decide whether "
            "this communication event is NORMAL or DEGRADED, with a natural-language explanation.\n\n"
            f"Message: {message}\n"
            f"SNR (dB): {snr:.2f}\n"
            f"BER: {ber:.3e}\n"
            f"Sentiment: {sentiment:.3f}\n\n"
            "You can later plug in an API call here (e.g. OpenAI, local model) and parse the response."
        )
