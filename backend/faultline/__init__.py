"""FaultLine: Failure-aware multi-agent microservice incident diagnosis."""

import os
import tempfile

# Keep matplotlib cache in a writable directory without touching user home config.
if "MPLCONFIGDIR" not in os.environ:
    os.environ["MPLCONFIGDIR"] = os.path.join(tempfile.gettempdir(), "faultline-mpl")

__version__ = "0.1.0"
