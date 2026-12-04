"""One linear attenuation for mix and references after loudness targeting."""
import math


def overflow_attenuation(peaks, target=0.99):
    if not math.isfinite(target) or not 0 < target < 1:
        raise ValueError("Invalid overflow peak target")
    if not peaks:
        raise ValueError("No output peaks supplied")
    for name, peak in peaks.items():
        if not math.isfinite(peak) or peak <= 0:
            raise ValueError(f"Silent/nonfinite output: {name}; peak={peak}")
    maximum = max(peaks.values())
    # Preserve the exact old gain whenever every final stream was admissible.
    # FLOAT values above full scale have not necessarily been hard-clipped;
    # reduce the shared gain, never clip samples or normalize speakers apart.
    return target / maximum if maximum >= 1.0 else 1.0
