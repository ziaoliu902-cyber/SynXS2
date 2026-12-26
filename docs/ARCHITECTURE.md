# SynXS 2.1 Architecture

SynXS 2.1 is a modular, physics-auditable, GPU-accelerated synchrotron SAXS/WAXS analysis platform bridging the gap between raw 2D detector integration (`pyFAI`) and atomistic Rietveld refinement (`Profex`/`GSAS-II`).

## Layer Diagram

```
+-----------------------------------------------------------------------------+
|  Interfaces:  8-Tab Desktop GUI  |  CLI (25 cmds)  |  MCP Server (21 tools) |
+-----------------------------------------------------------------------------+
|  Platform:    PluginRegistry     |  ReportBuilder  |  .synxsproj / UndoRedo |
|               Pauw 2017 Guardrails & Declarative JSON DAG WorkflowRunner    |
+-----------------------------------------------------------------------------+
|  Engines:     E1 Bayesian BG     |  E2 Geom Cov    |  E3 Coupled SAXS-WAXS  |
|               E4 Warped MCR      |  1D-AE Frame QC |  Global SAXS + MCMC    |
|               Aniso Pawley WAXS  |  2D Stress Ell. |  GIWAXS (qr, qz) Remap |
+-----------------------------------------------------------------------------+
|  Streaming &  OnlineStreamingPipeline (multi-threaded, radial zinger filter)|
|  Reduction:   Pauw (2017) Modular Pipeline  |  2D Polar Cake & Anisotropy   |
+-----------------------------------------------------------------------------+
|  I/O & Data:  HDF5/NeXus + FabIO |  Beamline Monitors | Water Abs. Scale    |
|               NXcanSAS / sasCIF  |  SQLite ProvenanceDB (SHA-256 lineage)   |
+-----------------------------------------------------------------------------+
```

## Subpackage Responsibilities

| Package | Role |
| --- | --- |
| `synxs2/io/` | Native HDF5/NeXus & FabIO readers, `.Iochamber`/`.fio`/EDF/NeXus monitors, Orthaber water absolute calibration, FAIR exporters, SQLite `ProvenanceDB`, `.synxsproj` project archives & `CommandHistory`. |
| `synxs2/guardrails/` | Pauw (2017) recipe auditor & DAG workflow executor. |
| `synxs2/reduction/` | Pauw (2017) modular pipeline (`clip_negative=False` default), three-tier `AdaptiveCSRIntegrator` (`ZeroCopyOpenCLIntegrator` unified-memory Intel/AMD iGPU, `TorchCSRIntegrator`/`TorchCake2DIntegrator` CUDA/XPU/MPS/CPU, Numba SIMD `fastmath=False` radial zinger + sparse-delta kernel, safe MPS `float32` guard), Engine 2 geometry covariance & Caglioti/Williamson–Hall, 2D polar cake harmonics & Herman orientation, dynamic zinger masking, batch runner. |
| `synxs2/streaming/` | Producer/consumer multi-threaded streaming pipeline, pinned double-buffered async raw-TIFF replay (`run_gpu_batch_stream_replay`), multi-detector HDF5 benchmarker, zero-copy in-VRAM `GPUInVRAMPhysicsStreamer` (2D→SAXS Guinier/Porod & 2D→WAXS harmonic stress/Herman $f_H$), vectorized `FastRadialZingerFilter`, `RingBuffer2D`, `FolderWatcher`, checkpointing. |
| `synxs2/reciprocal/` | 2D Debye–Scherrer ring ellipticity & multi-ring `m=0,1,2` harmonic wobble-vs-stress decoupling (`cubic_xec_factor`, wobble-corrected re-integration); GIWAXS/GISAXS Ewald-sphere `(qr, qz)` remapping with explicit missing-wedge mask & pole figures. |
| `synxs2/background/` | Engine 1 PyTorch MAP + GP Bayesian background subtraction & hybrid physics + 1D Autoencoder Frame QC. |
| `synxs2/saxs_models/` | Auto-Guinier/Porod/Kratky, Hansen (2000) BIFT, form factors (sphere, core-shell, cylinder, 3-slab bilayer, ellipsoid, mass-fractal, polydispersity), `CompositeModel`, `GlobalSAXSFitter`, and Goodman–Weare affine-invariant MCMC. |
| `synxs2/waxs_models/` | Structure-free Pawley/Le Bail variable-projection refiner with TCH pseudo-Voigt mixing and Stephens (1999) cubic anisotropic microstrain/size broadening. |
| `synxs2/coupled/` | Engine 3 cross-scale SAXS–WAXS overlap stitching, 1D correlation function, WAXS crystallinity index, and Babinet ambiguity resolution. |
| `synxs2/unmixing/` | Engine 4 GPU/CPU strain-decoupled Warped MCR, `ScaleSpaceWarpedMCR` (shift + Fourier broadening + `matrix_exp` ODE networks), `DualScalePhysicalMCR` (linear-$q$ Scherrer size + log-$q$ microstrain + amorphous halo + baseline), pure-NumPy MCR-ALS baseline, rank selection, and identifiability phase diagram tools. |
| `synxs2/plugins/` | Extensible decorator-based registry for monitors, SAXS models (synced with `MODEL_REGISTRY`), exporters, and QC rules. |
| `synxs2/reporting/` | Automated self-contained HTML5 (embedded base64 figures), LaTeX `booktabs`, and Markdown scientific reports. |
| `synxs2/agent_api/` | Typed JSON API & JSON-RPC 2.0 stdio MCP server exposing 21 physics-audited tools. |
| `synxs2/gui/` | 8-tab Tkinter desktop GUI with `MaskEditor`, light/dark themes, `.synxsproj` save/open, undo/redo, and `ProvenanceDB` browser. |
