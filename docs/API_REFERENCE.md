# SynXS 2.1 CLI & MCP API Reference

## CLI Subcommands (`python -m synxs2.cli <cmd>`) — 25 total

| Subcommand | Description |
| --- | --- |
| `reduce` | Pauw (2017) 2D→1D reduction with optional dynamic zinger mask, geometry covariance, `NXcanSAS`/`sasCIF`/script exports. |
| `bg-calibrate` | Engine 1 self-calibrating Bayesian background subtraction. |
| `unmix` | Engine 4 GPU/CPU Warped differentiable MCR phase & kinetic unmixing. |
| `coupled` | Engine 3 coupled SAXS–WAXS co-refinement & Babinet resolution. |
| `audit` | Pauw (2017) physics guardrail audit for a JSON recipe. |
| `workflow` | Execute a declarative JSON workflow DAG gated by `audit_recipe`. |
| `saxs-fit` | Auto-Guinier, BIFT, or analytical SAXS form-factor fitting. |
| `qc` | Hybrid 6-physics-feature + PyTorch 1D Autoencoder Frame QC. |
| `anisotropy` | 2D polar cake harmonic decomposition & Herman orientation factor. |
| `provenance` | Query or export JSON manifests from SQLite `ProvenanceDB`. |
| `stream-replay` | Replay an entire detector folder through `OnlineStreamingPipeline`. |
| `stress-2d` | Fit 2D Bragg ring ellipticity & differential biaxial stress. |
| `giwaxs-remap` | Remap 2D detector data into GIWAXS `(qr, qz)` reciprocal space & pole figure. |
| `waxs-refine` | Anisotropic WAXS Pawley/Le Bail full-pattern refinement. |
| `saxs-mcmc` | Goodman–Weare affine-invariant MCMC posterior sampling for 1D SAXS models. |
| `report` | Generate self-contained HTML5, LaTeX `booktabs`, or Markdown reports. |
| `plugins` | List registered plugins or dynamically load an external `.py` plugin file. |
| `unmix-scalespace` | Scale-space (shift + Fourier broadening) differentiable MCR-ODE unmixing. |
| `stress-harmonic` | Multi-ring `m=0,1,2` harmonic sample-wobble vs XEC-anisotropic biaxial stress decoupling. |
| `gpu-stream-bench` | Benchmark CUDA sparse-CSR kHz azimuthal integrator (`TorchCSRIntegrator`) on a folder. |
| `unmix-dualscale` | Dual-scale (linear-$q$ size + log-$q$ microstrain) amorphous+crystalline blind MCR with per-frame baseline. |
| `gpu-invram-stream` | Zero-copy in-VRAM 2D→SAXS Guinier/Porod or 2D→WAXS harmonic stress + Herman $f_H$ streaming. |
| `hardware-probe` | Probe CUDA dGPU, OpenCL unified-memory iGPU, Intel XPU, Apple MPS & Numba SIMD CPU tiers. |
| `mcp-serve` | Start JSON-RPC 2.0 MCP stdio server. |
| `gui` | Launch the 8-tab SynXS 2.1 desktop GUI. |

## MCP Tools (`synxs2.agent_api.MCPStdioServer`) — 21 total

1. `audit_recipe`
2. `inspect_hdf5`
3. `reduce_frame`
4. `calibrate_empirical_resolution`
5. `run_bayesian_bg`
6. `run_frame_qc`
7. `fit_saxs_model`
8. `run_warped_mcr`
9. `run_coupled_saxs_waxs`
10. `query_provenance_db`
11. `fit_2d_stress_ellipse`
12. `remap_giwaxs_qr_qz`
13. `refine_waxs_anisotropic`
14. `run_saxs_mcmc`
15. `generate_experiment_report`
16. `run_scale_space_mcr`
17. `decouple_harmonic_stress`
18. `gpu_batch_integrate`
19. `run_dual_scale_mcr`
20. `gpu_invram_physics_stream`
21. `probe_hardware_backends`

## Quick Plugin Example

```python
from synxs2.plugins import register_saxs_model
import numpy as np

@register_saxs_model(name="my_exp", param_names=["scale", "decay", "bg"])
def my_exp(q, scale=1.0, decay=5.0, bg=0.0):
    return scale * np.exp(-decay * q) + bg
```

Registered SAXS models automatically become selectable in `SAXSModelFitter("my_exp")`.
