"""Central configuration for the project."""

from dataclasses import dataclass

@dataclass
class SignalConfig:
    fs: float = 8000.0          # Sampling frequency (Hz)
    samples_per_symbol: int = 8
    default_snr_db: float = 10.0

@dataclass
class NLPConfig:
    lowercase: bool = True
    remove_punct: bool = True
    strip_numbers: bool = False

@dataclass
class ExperimentConfig:
    n_messages: int = 5
    random_seed: int = 42

signal_cfg = SignalConfig()
nlp_cfg = NLPConfig()
exp_cfg = ExperimentConfig()
