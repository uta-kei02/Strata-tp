"""ComfyUI node pack for the xmoe_rw cross-model interface engine.

ComfyUI only reads ``NODE_CLASS_MAPPINGS`` / ``NODE_DISPLAY_NAME_MAPPINGS``, so
the pack also works as a plain Python package: importing it never requires a
running ComfyUI, which is what makes the offline tests possible.
"""

from __future__ import annotations

from .bootstrap import ensure_paths
from .nodes import (
    CATEGORY,
    DISPLAY_NAME,
    NODE_NAME,
    XmoeRwInterfaceBridge,
    apply_bridge,
    default_out_dir,
    precheck,
)

NODE_CLASS_MAPPINGS = {NODE_NAME: XmoeRwInterfaceBridge}
NODE_DISPLAY_NAME_MAPPINGS = {NODE_NAME: DISPLAY_NAME}

__all__ = [
    "NODE_CLASS_MAPPINGS",
    "NODE_DISPLAY_NAME_MAPPINGS",
    "NODE_NAME",
    "DISPLAY_NAME",
    "CATEGORY",
    "XmoeRwInterfaceBridge",
    "apply_bridge",
    "default_out_dir",
    "precheck",
    "ensure_paths",
]
