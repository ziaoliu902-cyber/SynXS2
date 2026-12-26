# -*- coding: utf-8 -*-
"""
Extensible Plugin Registry (`synxs2.plugins.registry`).

Allows beamline scientists and users to register custom:
  - Monitor parsers (`@register_monitor`)
  - 1D SAXS models (`@register_saxs_model`, automatically exposed in `MODEL_REGISTRY` & `SAXSModelFitter`)
  - Custom data exporters (`@register_exporter`)
  - Custom QC rules (`@register_qc_rule`)

Supports dynamic loading from external `.py` files via `load_plugin_file(path)`.
"""

from __future__ import annotations

import hashlib
import importlib.util
import os
from dataclasses import dataclass, field
from typing import Any, Callable

from ..saxs_models.form_factors import MODEL_REGISTRY


@dataclass
class PluginRecord:
    """Metadata descriptor for a registered SynXS 2.1 plugin entry."""

    name: str
    kind: str                     # monitor | saxs_model | exporter | qc_rule
    handler: Callable[..., Any]
    description: str = ""
    version: str = "1.0.0"
    author: str = "SynXS"
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "kind": self.kind,
            "description": self.description,
            "version": self.version,
            "author": self.author,
            "extra": dict(self.extra),
        }


class PluginRegistry:
    """Central registry managing SynXS 2.1 beamline & modeling extensions."""

    VALID_KINDS = ("monitor", "saxs_model", "exporter", "qc_rule")

    def __init__(self, sync_saxs_registry: bool = True) -> None:
        self._sync_saxs = bool(sync_saxs_registry)
        self._records: dict[str, dict[str, PluginRecord]] = {k: {} for k in self.VALID_KINDS}
        self._loaded_files: list[str] = []

    def register(
        self,
        kind: str,
        name: str,
        handler: Callable[..., Any],
        description: str = "",
        version: str = "1.0.0",
        author: str = "SynXS",
        **extra: Any,
    ) -> PluginRecord:
        if kind not in self.VALID_KINDS:
            raise ValueError(f"Unsupported plugin kind {kind!r}; choose from {self.VALID_KINDS}.")
        doc_line = (handler.__doc__ or "").strip().splitlines()[0] if (handler.__doc__ or "").strip() else ""
        rec = PluginRecord(
            name=name,
            kind=kind,
            handler=handler,
            description=description or doc_line,
            version=version,
            author=author,
            extra=extra,
        )
        self._records[kind][name] = rec
        if kind == "saxs_model" and self._sync_saxs:
            pnames = list(extra.get("param_names", []))
            if not pnames:
                raise ValueError("saxs_model plugin requires `param_names=[...]`.")
            MODEL_REGISTRY[name] = (handler, pnames)
        return rec

    def register_monitor(
        self,
        name: str,
        description: str = "",
        extensions: tuple[str, ...] = (),
        version: str = "1.0.0",
        author: str = "SynXS",
    ) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
        def _deco(fn: Callable[..., Any]) -> Callable[..., Any]:
            self.register("monitor", name, fn, description=description, version=version, author=author, extensions=list(extensions))
            return fn
        return _deco

    def register_saxs_model(
        self,
        name: str,
        param_names: list[str],
        description: str = "",
        version: str = "1.0.0",
        author: str = "SynXS",
    ) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
        def _deco(fn: Callable[..., Any]) -> Callable[..., Any]:
            self.register("saxs_model", name, fn, description=description, version=version, author=author, param_names=list(param_names))
            return fn
        return _deco

    def register_exporter(
        self,
        name: str,
        extension: str,
        description: str = "",
        version: str = "1.0.0",
        author: str = "SynXS",
    ) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
        def _deco(fn: Callable[..., Any]) -> Callable[..., Any]:
            self.register("exporter", name, fn, description=description, version=version, author=author, extension=extension)
            return fn
        return _deco

    def register_qc_rule(
        self,
        name: str,
        description: str = "",
        version: str = "1.0.0",
        author: str = "SynXS",
    ) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
        def _deco(fn: Callable[..., Any]) -> Callable[..., Any]:
            self.register("qc_rule", name, fn, description=description, version=version, author=author)
            return fn
        return _deco

    def get(self, kind: str, name: str) -> PluginRecord:
        if kind not in self._records or name not in self._records[kind]:
            raise KeyError(f"Plugin ({kind}, {name!r}) not registered.")
        return self._records[kind][name]

    def has(self, kind: str, name: str) -> bool:
        return kind in self._records and name in self._records[kind]

    def list_plugins(self, kind: str | None = None) -> list[dict[str, Any]]:
        kinds = [kind] if kind is not None else list(self.VALID_KINDS)
        out: list[dict[str, Any]] = []
        for k in kinds:
            for rec in self._records.get(k, {}).values():
                out.append(rec.to_dict())
        return out

    def load_plugin_file(self, path: str) -> str:
        """Dynamically import an external Python plugin file so its decorators execute."""
        abs_p = os.path.abspath(path)
        if not os.path.exists(abs_p):
            raise FileNotFoundError(f"Plugin file not found: {abs_p}")
        digest = hashlib.sha256(abs_p.encode("utf-8")).hexdigest()[:10]
        mod_name = f"synxs2_ext_plugin_{digest}"
        spec = importlib.util.spec_from_file_location(mod_name, abs_p)
        if spec is None or spec.loader is None:
            raise ImportError(f"Cannot load plugin module from {abs_p}")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        if hasattr(mod, "register") and callable(mod.register):
            mod.register(self)
        self._loaded_files.append(abs_p)
        return mod_name

    def unregister(self, kind: str, name: str) -> bool:
        if kind in self._records and name in self._records[kind]:
            del self._records[kind][name]
            if kind == "saxs_model" and self._sync_saxs and name in MODEL_REGISTRY:
                del MODEL_REGISTRY[name]
            return True
        return False


GLOBAL_PLUGIN_REGISTRY = PluginRegistry(sync_saxs_registry=True)


def register_monitor(*args: Any, **kwargs: Any):
    return GLOBAL_PLUGIN_REGISTRY.register_monitor(*args, **kwargs)


def register_saxs_model(*args: Any, **kwargs: Any):
    return GLOBAL_PLUGIN_REGISTRY.register_saxs_model(*args, **kwargs)


def register_exporter(*args: Any, **kwargs: Any):
    return GLOBAL_PLUGIN_REGISTRY.register_exporter(*args, **kwargs)


def register_qc_rule(*args: Any, **kwargs: Any):
    return GLOBAL_PLUGIN_REGISTRY.register_qc_rule(*args, **kwargs)
