# -*- coding: utf-8 -*-
"""
SynXS 2.1 — Physics-auditable, hardware-adaptive SAXS/WAXS reduction and inverse-analysis platform.

Modules
-------
- synxs2.io          : Native HDF5/NeXus + FabIO readers, monitor parsers, FAIR exporters,
                       water absolute calibration, SQLite ProvenanceDB, .synxsproj archives
- synxs2.guardrails  : Pauw (2017) physics audit engine & declarative DAG workflow runner
- synxs2.reduction   : Modular Pauw (2017) pipeline, Engine 2 (geometry covariance + desmearing),
                       2D polar cake anisotropy, dynamic zinger masking, batch runner
- synxs2.streaming   : Online multi-threaded streaming pipeline, vectorized radial zinger filter,
                       folder watcher, ring buffer, & full-dataset throughput replay benchmark
- synxs2.reciprocal  : 2D Debye-Scherrer ring stress ellipse fitting & GIWAXS/GISAXS (qr, qz) remap
- synxs2.background  : Engine 1 (self-calibrating Bayesian BG) & Hybrid Physics + 1D-AE Frame QC
- synxs2.saxs_models : Auto-Guinier/Porod, BIFT, form factors, ellipsoid/fractal/polydisperse,
                       CompositeModel, GlobalSAXSFitter, & Goodman-Weare affine-invariant MCMC
- synxs2.waxs_models : Anisotropic WAXS Pawley/Le Bail full-pattern refiner (Stephens microstrain)
- synxs2.coupled     : Engine 3 (cross-scale physically coupled SAXS-WAXS co-refinement)
- synxs2.unmixing    : Engine 4 (strain/swelling-decoupled differentiable Warped MCR + MCR-ALS)
- synxs2.plugins     : Extensible plugin registry (monitors, SAXS models, exporters, QC rules)
- synxs2.reporting   : Automated HTML5, LaTeX booktabs, & Markdown publication report builder
- synxs2.agent_api   : Typed JSON API & MCP JSON-RPC 2.0 stdio server (21 audited tools)
- synxs2.gui         : 8-tab modular tkinter/ttk bilingual desktop GUI with MaskEditor, Undo/Redo, & Provenance browser
"""

import os
os.environ.setdefault("PYFAI_OPENCL", "False")

__version__ = "2.1.0"

__all__ = ["__version__"]
