"""Display labels for supported base models and optimization schemes."""
from typing import Final

BASE_MODEL_LABELS: Final[dict[str, str]] = {
    "sam2_tiny": "SAM2.1-Tiny",
    "sam2_small": "SAM2.1-Small",
    "sam2_base": "SAM2.1-Base",
    "sam2_large": "SAM2.1-Large",
    "sam2_large_rcms": "SAM2.1-Large + RCMS",
    "sam3": "SAM3",
}

SCHEME_LABELS: Final[dict[str, str]] = {
    "base": "Baseline",
    "appearance": "Lite",
    "coverage": "Coverage",
    "coverage_emp": "Coverage + EMP",
    "hybrid_emp": "Full",
}
