"""Reusable aligned-source meeting simulation; heavy dependencies load on demand."""

from .contracts import normalize_for_alignment, overlap_metrics, validate_words

__all__ = ["normalize_for_alignment", "overlap_metrics", "validate_words"]
