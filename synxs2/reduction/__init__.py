# -*- coding: utf-8 -*-
from .pauw_pipeline import (
    ReductionConfig,
    ReductionResult,
    integrate_frame,
    curate_replace_curve,
)
from .geometry_cov import (
    GeometryUncertainty,
    GeometryResolutionResult,
    CagliotiCalibrationResult,
    propagate_geometry_covariance,
    desmear_forward_convolved,
    fit_resolution_aware_peak,
    fit_pvoigt_peak_window,
    calibrate_empirical_resolution,
    williamson_hall_analysis,
)
from .anisotropy import (
    Cake2DResult,
    AnisotropyResult,
    HermanOrientationResult,
    integrate_cake_2d,
    decompose_azimuthal_harmonics,
    compute_hermans_orientation,
    integrate_sector_pair,
)
from .dynamic_mask import (
    DynamicMaskResult,
    detect_dynamic_2d_outliers,
    apply_dynamic_zinger_mask,
)
from .batch_runner import (
    BatchJobItem,
    BatchSummary,
    BatchReductionRunner,
)
from .gpu_csr_integrator import (
    GPUCake2DBatchResult,
    GPUCSRBatchResult,
    TorchCake2DIntegrator,
    TorchCSRIntegrator,
)
from .hardware_backends import (
    AdaptiveCSRIntegrator,
    ZeroCopyOpenCLIntegrator,
    numba_radial_zinger_sparse_delta,
    probe_hardware_tiers,
    select_torch_device_and_dtype,
)

__all__ = [
    "ReductionConfig",
    "ReductionResult",
    "integrate_frame",
    "curate_replace_curve",
    "GeometryUncertainty",
    "GeometryResolutionResult",
    "CagliotiCalibrationResult",
    "propagate_geometry_covariance",
    "desmear_forward_convolved",
    "fit_resolution_aware_peak",
    "fit_pvoigt_peak_window",
    "calibrate_empirical_resolution",
    "williamson_hall_analysis",
    "Cake2DResult",
    "AnisotropyResult",
    "HermanOrientationResult",
    "integrate_cake_2d",
    "decompose_azimuthal_harmonics",
    "compute_hermans_orientation",
    "integrate_sector_pair",
    "DynamicMaskResult",
    "detect_dynamic_2d_outliers",
    "apply_dynamic_zinger_mask",
    "BatchJobItem",
    "BatchSummary",
    "BatchReductionRunner",
    "GPUCSRBatchResult",
    "TorchCSRIntegrator",
    "GPUCake2DBatchResult",
    "TorchCake2DIntegrator",
    "select_torch_device_and_dtype",
    "probe_hardware_tiers",
    "numba_radial_zinger_sparse_delta",
    "ZeroCopyOpenCLIntegrator",
    "AdaptiveCSRIntegrator",
]
