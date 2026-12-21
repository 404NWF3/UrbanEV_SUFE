"""Fixed ADR-024 blend with calibration independent of the test score distribution."""

import numpy as np

WEIGHT_TREE = 0.70


def percentile(history, current):
    """Frozen mid-CDF. Each query is independent of all other evaluation rows."""
    ref = np.sort(history)
    return (np.searchsorted(ref, current, "left") + np.searchsorted(ref, current, "right")) / (
        2 * len(ref)
    )


def contributions(tree_dec, neural_dec, tree, neural):
    """Return ungated weighted percentiles. Apply eligibility at selection time."""
    return (WEIGHT_TREE * percentile(tree_dec, tree), (1 - WEIGHT_TREE) * percentile(neural_dec, neural))


if __name__ == "__main__":
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from run import main

    main()
