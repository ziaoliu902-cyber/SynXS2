# -*- coding: utf-8 -*-
from . import builtin_examples as _builtin_examples  # noqa: F401 — register built-ins on import
from .registry import (
    GLOBAL_PLUGIN_REGISTRY,
    PluginRecord,
    PluginRegistry,
    register_exporter,
    register_monitor,
    register_qc_rule,
    register_saxs_model,
)

__all__ = [
    "PluginRecord",
    "PluginRegistry",
    "GLOBAL_PLUGIN_REGISTRY",
    "register_monitor",
    "register_saxs_model",
    "register_exporter",
    "register_qc_rule",
]
