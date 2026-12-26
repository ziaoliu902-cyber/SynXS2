# -*- coding: utf-8 -*-
"""Windowless desktop launcher for SynXS 2.1 bilingual GUI."""

from __future__ import annotations

import os
import sys

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)
os.chdir(ROOT_DIR)

from synxs2.gui import launch_gui

if __name__ == "__main__":
    launch_gui(
        provenance_db_path=os.path.join(ROOT_DIR, "synxs2_provenance.db"),
        lang="zh",
    )
