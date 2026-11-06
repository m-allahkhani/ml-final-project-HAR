"""Statistical machine learning pipeline for WISDM v1.1 human activity recognition.

This package is the shared implementation used by all PT1-PT8 stages of the
course project. It is intentionally small and readable: every statistical
routine that the assignments ask students to understand (Gaussian Bayes,
Mahalanobis distance, EM for Gaussian mixtures, Forward and Viterbi) is
implemented explicitly with NumPy instead of being hidden inside a library.
"""

from . import config  # noqa: F401

__all__ = ["config"]
__version__ = "1.0.0"
