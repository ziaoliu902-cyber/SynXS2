# -*- coding: utf-8 -*-
from .i18n import SUPPORTED_LANGUAGES, apply_language_to_widget_tree, tr
from .main_window import SynXS2App, launch_gui
from .mask_editor import MaskEditorDialog

__all__ = [
    "SynXS2App",
    "launch_gui",
    "MaskEditorDialog",
    "SUPPORTED_LANGUAGES",
    "apply_language_to_widget_tree",
    "tr",
]
