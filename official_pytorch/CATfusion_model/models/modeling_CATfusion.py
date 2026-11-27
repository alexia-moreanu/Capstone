"""Case-sensitivity shim for Linux.

Upstream Wanglabsmu/CATfusion scripts import `models.modeling_CATfusion`,
while the file in the repository is named `models/modeling_catfusion.py`.
This shim preserves the upstream files verbatim while allowing imports to work on Linux.
"""
from models.modeling_catfusion import *  # noqa: F401,F403
