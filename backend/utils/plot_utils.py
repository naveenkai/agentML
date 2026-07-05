"""Matplotlib figure → base64 data URL helper.

Currently unused — plots flow back from the kernel directly as base64
PNGs captured by the IOPub message stream (see executor/notebook.py's
`_drain` handler for `display_data`/`execute_result` messages with
`image/png`). Kept as a utility for future server-side plot generation.
"""

import base64
import io
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def fig_to_base64(fig) -> str:
    """Convert a matplotlib figure to a base64-encoded PNG string."""
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=100, bbox_inches="tight")
    buf.seek(0)
    b64 = base64.b64encode(buf.read()).decode("utf-8")
    plt.close(fig)
    return f"data:image/png;base64,{b64}"
