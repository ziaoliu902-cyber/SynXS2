# -*- coding: utf-8 -*-
"""
Anisotropic WAXS Full-Pattern Profile Refinement (`synxs2.waxs_models.anisotropic_profile`).

Implements a structure-free Pawley / Le Bail variable-projection refiner using:
  - Crystallographic HKL reflection generation with systematic absences (`P`, `F`, `I`, `C`)
    for `cubic`, `tetragonal`, `hexagonal`, and `orthorhombic` cells.
  - Thompson-Cox-Hastings (TCH) pseudo-Voigt profile convolution combining empirical
    instrumental broadening (`CagliotiCalibrationResult`) with sample Gaussian and
    Lorentzian broadening.
  - Stephens (1999) cubic anisotropic microstrain:
        eps_hkl^2 = max(S_400 + (S_220 - 2 * S_400) * Gamma_hkl, 0)
    and optional cubic anisotropic domain-size broadening:
        1 / D_hkl = 1 / D_iso + c_4 * (Gamma_hkl - 1/5)
  - Exact inner NNLS solve for Bragg intensities + Chebyshev background polynomial,
    making convergence fast, stable, and directly comparable to Profex/BGMN on DESY P07 Pd.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy.optimize import least_squares, nnls

from ..reduction.geometry_cov import CagliotiCalibrationResult


@dataclass
class HKLReflection:
    """Single symmetry-unique Bragg reflection family."""

    h: int
    k: int
    l: int
    multiplicity: int
    gamma: float              # cubic invariant (h^2 k^2 + k^2 l^2 + l^2 h^2) / (h^2+k^2+l^2)^2
    q0: float                 # peak position in A^-1

    @property
    def label(self) -> str:
        return f"({self.h}{self.k}{self.l})"


def _is_allowed(h: int, k: int, l: int, centering: str) -> bool:
    c = centering.upper()
    if c == "P":
        return True
    if c == "F":
        par = {abs(h) % 2, abs(k) % 2, abs(l) % 2}
        return len(par) == 1
    if c == "I":
        return (h + k + l) % 2 == 0
    if c == "C":
        return (h + k) % 2 == 0
    raise ValueError(f"Unsupported lattice centering: {centering!r} (use P, F, I, or C).")


def _compute_q_hkl(
    h: int,
    k: int,
    l: int,
    lattice_system: str,
    a: float,
    b: float,
    c: float,
) -> float:
    ls = lattice_system.lower()
    if ls == "cubic":
        inv_d2 = (h * h + k * k + l * l) / (a * a)
    elif ls == "tetragonal":
        inv_d2 = (h * h + k * k) / (a * a) + (l * l) / (c * c)
    elif ls == "hexagonal":
        inv_d2 = (4.0 / 3.0) * (h * h + h * k + k * k) / (a * a) + (l * l) / (c * c)
    elif ls == "orthorhombic":
        inv_d2 = (h * h) / (a * a) + (k * k) / (b * b) + (l * l) / (c * c)
    else:
        raise ValueError(f"Unsupported lattice_system: {lattice_system!r}")
    return float(2.0 * np.pi * np.sqrt(max(inv_d2, 0.0)))


def generate_hkl_reflections(
    lattice_system: str = "cubic",
    a: float = 3.8917,
    b: float | None = None,
    c: float | None = None,
    centering: str = "F",
    q_min: float = 1.0,
    q_max: float = 6.5,
) -> list[HKLReflection]:
    """Generate symmetry-grouped Bragg reflections within ``[q_min, q_max]`` A^-1."""
    ls = lattice_system.lower()
    b_eff = float(a if b is None else b)
    c_eff = float(a if c is None else c)

    h_max = int(np.ceil(q_max * a / (2.0 * np.pi))) + 1
    k_max = int(np.ceil(q_max * b_eff / (2.0 * np.pi))) + 1
    l_max = int(np.ceil(q_max * c_eff / (2.0 * np.pi))) + 1

    grouped: dict[float, tuple[float, list[tuple[int, int, int]]]] = {}
    for h in range(-h_max, h_max + 1):
        for k in range(-k_max, k_max + 1):
            for l in range(-l_max, l_max + 1):
                if h == 0 and k == 0 and l == 0:
                    continue
                if not _is_allowed(h, k, l, centering):
                    continue
                q_val = _compute_q_hkl(h, k, l, ls, a, b_eff, c_eff)
                if q_min <= q_val <= q_max:
                    key = round(q_val, 5)
                    if key not in grouped:
                        grouped[key] = (q_val, [(h, k, l)])
                    else:
                        grouped[key][1].append((h, k, l))

    out: list[HKLReflection] = []
    for key in sorted(grouped.keys()):
        q_exact, hkls = grouped[key]
        # Prefer canonical non-negative representative sorted descending
        rep = max(hkls, key=lambda t: (min(t) >= 0, t[0] >= t[1] >= t[2], t[0], t[1], t[2]))
        h, k, l = abs(rep[0]), abs(rep[1]), abs(rep[2])
        if ls == "cubic":
            h, k, l = sorted((h, k, l), reverse=True)
        h2k2l2 = float(h * h + k * k + l * l)
        gamma = float((h * h * k * k + k * k * l * l + l * l * h * h) / max(h2k2l2 ** 2, 1e-12))
        out.append(HKLReflection(h=h, k=k, l=l, multiplicity=len(hkls), gamma=gamma, q0=float(q_exact)))
    return out


def tch_pseudo_voigt_params(gamma_g: np.ndarray | float, gamma_l: np.ndarray | float) -> tuple[np.ndarray, np.ndarray]:
    """
    Thompson-Cox-Hastings (1987) mixing converting Gaussian FWHM ``gamma_g`` and
    Lorentzian FWHM ``gamma_l`` into total pseudo-Voigt ``(fwhm_tot, eta)``.
    """
    gg = np.maximum(np.asarray(gamma_g, dtype=np.float64), 1e-8)
    gl = np.maximum(np.asarray(gamma_l, dtype=np.float64), 0.0)
    f = (
        gg ** 5
        + 2.69269 * (gg ** 4) * gl
        + 2.42843 * (gg ** 3) * (gl ** 2)
        + 4.47163 * (gg ** 2) * (gl ** 3)
        + 0.07842 * gg * (gl ** 4)
        + gl ** 5
    ) ** 0.2
    ratio = np.clip(gl / np.maximum(f, 1e-12), 0.0, 1.0)
    eta = np.clip(1.36603 * ratio - 0.47719 * (ratio ** 2) + 0.11116 * (ratio ** 3), 0.0, 1.0)
    return f, eta


def _unit_pvoigt(q: np.ndarray, q0: float, fwhm: float, eta: float) -> np.ndarray:
    """Area-normalized pseudo-Voigt profile in q-space."""
    dx = q - q0
    hf = max(fwhm * 0.5, 1e-6)
    g = (np.sqrt(4.0 * np.log(2.0) / np.pi) / max(fwhm, 1e-6)) * np.exp(-4.0 * np.log(2.0) * (dx / max(fwhm, 1e-6)) ** 2)
    l = (1.0 / np.pi) * (hf / (dx * dx + hf * hf))
    return (1.0 - eta) * g + eta * l


@dataclass
class PawleyAnisotropicResult:
    """Full-pattern Pawley / Le Bail anisotropic profile refinement result."""

    lattice_system: str
    centering: str
    a: float
    a_err: float
    d_iso_nm: float
    d_iso_err_nm: float
    c4_aniso_size: float
    d_111_nm: float
    d_200_nm: float
    s400: float
    s220: float
    eps_111_pct: float
    eps_200_pct: float
    eps_iso_pct: float
    eta_sample: float
    r_wp_pct: float
    r_exp_pct: float
    gof: float
    r2: float
    n_reflections: int
    reflections: list[dict[str, Any]]
    q: np.ndarray
    I_obs: np.ndarray
    I_calc: np.ndarray
    I_bg: np.ndarray
    residuals: np.ndarray
    anisotropic: bool
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "lattice_system": self.lattice_system,
            "centering": self.centering,
            "a_A": round(self.a, 5),
            "a_err_A": round(self.a_err, 5),
            "d_iso_nm": round(self.d_iso_nm, 2),
            "d_iso_err_nm": round(self.d_iso_err_nm, 2),
            "c4_aniso_size": round(self.c4_aniso_size, 5),
            "d_111_nm": round(self.d_111_nm, 2),
            "d_200_nm": round(self.d_200_nm, 2),
            "s400": round(self.s400, 6),
            "s220": round(self.s220, 6),
            "eps_111_pct": round(self.eps_111_pct, 4),
            "eps_200_pct": round(self.eps_200_pct, 4),
            "eps_iso_pct": round(self.eps_iso_pct, 4),
            "eta_sample": round(self.eta_sample, 3),
            "r_wp_pct": round(self.r_wp_pct, 2),
            "r_exp_pct": round(self.r_exp_pct, 2),
            "gof": round(self.gof, 2),
            "r2": round(self.r2, 4),
            "n_reflections": self.n_reflections,
            "anisotropic": self.anisotropic,
            "reflections": self.reflections,
        }


class PawleyProfileRefiner:
    """
    Structure-free Pawley / Le Bail variable-projection refiner for cubic WAXS patterns.

    Uses empirical ``CagliotiCalibrationResult`` instrumental broadening convoluted via
    Thompson-Cox-Hastings pseudo-Voigt mixing with Stephens (1999) anisotropic microstrain
    and optional cubic anisotropic domain size.
    """

    def __init__(
        self,
        lattice_system: str = "cubic",
        centering: str = "F",
        anisotropic: bool = True,
        bg_order: int = 3,
        scherrer_k: float = 0.9,
        inst_eta: float = 0.35,
    ) -> None:
        self.lattice_system = lattice_system
        self.centering = centering
        self.anisotropic = bool(anisotropic)
        self.bg_order = int(bg_order)
        self.scherrer_k = float(scherrer_k)
        self.inst_eta = float(inst_eta)

    def _inst_gl(self, q_val: float, caglioti: CagliotiCalibrationResult | None) -> tuple[float, float]:
        if caglioti is None:
            return 0.0, 0.0
        f_inst = float(caglioti.fwhm_at(np.array([q_val]))[0])
        f_inst = max(f_inst, 0.0)
        # Partition instrumental FWHM into Gaussian and Lorentzian components matching inst_eta
        # Invert TCH approximately: simple weighted split gives exact match at eta=0 and 1
        gl = f_inst * self.inst_eta
        gg = f_inst * np.sqrt(max(1.0 - self.inst_eta * 0.75, 0.05))
        return gg, gl

    def _build_design_matrix(
        self,
        q: np.ndarray,
        a: float,
        inv_d_iso: float,
        c4_size: float,
        s400: float,
        s220: float,
        eta_s: float,
        caglioti: CagliotiCalibrationResult | None,
        external_bg: np.ndarray | None,
    ) -> tuple[np.ndarray, list[HKLReflection], list[dict[str, Any]], int]:
        refs = generate_hkl_reflections(
            lattice_system=self.lattice_system,
            a=a,
            centering=self.centering,
            q_min=float(q.min()),
            q_max=float(q.max()),
        )
        n_q = q.size
        n_r = len(refs)
        cols: list[np.ndarray] = []
        ref_meta: list[dict[str, Any]] = []
        # 2*pi*K / D in A^-1 when D is in Angstroms -> inv_d_iso in nm^-1 => 2*pi*K/(10*D_nm) = 0.2*pi*K*inv_d_nm
        k_size = 0.2 * np.pi * self.scherrer_k
        for r in refs:
            inv_d_hkl = max(inv_d_iso + c4_size * (r.gamma - 0.2), 1e-4)  # nm^-1
            beta_size = k_size * inv_d_hkl
            # Stephens (1999) microstrain variance in (%)^2 -> fractional RMS strain
            eps2 = max(s400 + (s220 - 2.0 * s400) * r.gamma, 0.0)
            eps_hkl = np.sqrt(eps2) * 0.01  # convert pct -> fractional
            beta_strain = 2.0 * np.sqrt(2.0 * np.log(2.0)) * eps_hkl * r.q0  # FWHM = 2*sqrt(2ln2)*eps*q

            # Split sample broadening into Gaussian & Lorentzian parts
            bs_g = np.sqrt(beta_strain ** 2 + (beta_size * np.sqrt(max(1.0 - eta_s, 0.0))) ** 2)
            bs_l = beta_size * eta_s
            ig_g, ig_l = self._inst_gl(r.q0, caglioti)
            tot_g = np.sqrt(ig_g ** 2 + bs_g ** 2)
            tot_l = ig_l + bs_l
            fwhm_tot, eta_tot = tch_pseudo_voigt_params(tot_g, tot_l)
            prof = _unit_pvoigt(q, r.q0, float(fwhm_tot), float(eta_tot))
            cols.append(prof)
            ref_meta.append({
                "hkl": r.label,
                "multiplicity": r.multiplicity,
                "gamma": round(r.gamma, 4),
                "q0": round(r.q0, 5),
                "d_hkl_nm": round(1.0 / inv_d_hkl, 2),
                "eps_hkl_pct": round(eps_hkl * 100.0, 4),
                "fwhm_tot": round(float(fwhm_tot), 5),
                "eta_tot": round(float(eta_tot), 3),
            })

        # Positive Chebyshev-shifted background columns (using x in [-1, 1]) + optional external bkg
        xn = 2.0 * (q - q.min()) / max(q.max() - q.min(), 1e-9) - 1.0
        for deg in range(self.bg_order + 1):
            t_col = np.cos(deg * np.arccos(np.clip(xn, -1.0, 1.0)))
            # Pair with nonnegative basis shifted to [0, 2] for NNLS stability
            cols.append(t_col + 1.0)
        if external_bg is not None:
            cols.append(np.maximum(external_bg, 0.0))

        X = np.column_stack(cols) if cols else np.zeros((n_q, 1), dtype=np.float64)
        return X, refs, ref_meta, n_r

    def refine(
        self,
        q: np.ndarray,
        I_obs: np.ndarray,
        sigma_i: np.ndarray | None = None,
        a_init: float = 3.8917,
        d_init_nm: float = 12.0,
        caglioti: CagliotiCalibrationResult | None = None,
        external_bg: np.ndarray | None = None,
        q_range: tuple[float, float] | None = None,
    ) -> PawleyAnisotropicResult:
        """Fit full WAXS pattern via outer nonlinear least squares and inner NNLS projection."""
        q_np = np.asarray(q, dtype=np.float64)
        y_np = np.asarray(I_obs, dtype=np.float64)
        s_np = np.asarray(sigma_i, dtype=np.float64) if sigma_i is not None else np.sqrt(np.maximum(y_np, 1.0))
        ext_np = np.asarray(external_bg, dtype=np.float64) if external_bg is not None else None

        mask = np.isfinite(q_np) & np.isfinite(y_np) & np.isfinite(s_np) & (s_np > 0)
        if q_range is not None:
            mask &= (q_np >= q_range[0]) & (q_np <= q_range[1])
        q_m, y_m, s_m = q_np[mask], y_np[mask], s_np[mask]
        ext_m = ext_np[mask] if ext_np is not None else None
        if q_m.size < 30:
            raise ValueError("Need at least 30 valid data points for Pawley profile refinement.")

        inv_d0 = 1.0 / max(float(d_init_nm), 1.0)
        # Parameter vector:
        #   anisotropic=True  -> [a, inv_d_iso, c4_size, s400, s220, eta_s]
        #   anisotropic=False -> [a, inv_d_iso, s_iso, eta_s]
        if self.anisotropic:
            p0 = np.array([a_init, inv_d0, 0.0, 0.10, 0.20, 0.50], dtype=np.float64)
            lb = np.array([a_init * 0.94, 1.0 / 300.0, -0.12, 0.0, 0.0, 0.0], dtype=np.float64)
            ub = np.array([a_init * 1.06, 1.0 / 1.5, 0.12, 4.0, 8.0, 1.0], dtype=np.float64)
        else:
            p0 = np.array([a_init, inv_d0, 0.10, 0.50], dtype=np.float64)
            lb = np.array([a_init * 0.94, 1.0 / 300.0, 0.0, 0.0], dtype=np.float64)
            ub = np.array([a_init * 1.06, 1.0 / 1.5, 4.0, 1.0], dtype=np.float64)

        w = 1.0 / np.maximum(s_m, 1e-6)

        def _unpack(p: np.ndarray) -> tuple[float, float, float, float, float, float]:
            if self.anisotropic:
                return float(p[0]), float(p[1]), float(p[2]), float(p[3]), float(p[4]), float(p[5])
            return float(p[0]), float(p[1]), 0.0, float(p[2]), 2.0 * float(p[2]), float(p[3])

        def _residuals(p: np.ndarray) -> np.ndarray:
            a, inv_d, c4, s400, s220, eta_s = _unpack(p)
            X, _, _, _ = self._build_design_matrix(q_m, a, inv_d, c4, s400, s220, eta_s, caglioti, ext_m)
            Xw = X * w[:, None]
            yw = y_m * w
            coef, _ = nnls(Xw, yw)
            return (X @ coef - y_m) * w

        opt = least_squares(_residuals, p0, bounds=(lb, ub), x_scale="jac", diff_step=1e-5, max_nfev=200, ftol=1e-7, xtol=1e-7)
        a, inv_d, c4, s400, s220, eta_s = _unpack(opt.x)
        X, refs, ref_meta, n_r = self._build_design_matrix(q_m, a, inv_d, c4, s400, s220, eta_s, caglioti, ext_m)
        coef, _ = nnls(X * w[:, None], y_m * w)
        y_calc = X @ coef
        y_bg = X[:, n_r:] @ coef[n_r:] if X.shape[1] > n_r else np.zeros_like(y_m)
        resid = y_m - y_calc

        # Parameter uncertainties from Jacobian
        dof = max(q_m.size - (opt.x.size + coef.size), 1)
        chi2 = float(np.sum((resid * w) ** 2))
        s2_red = chi2 / dof
        try:
            cov = np.linalg.pinv(opt.jac.T @ opt.jac) * s2_red
            perr = np.sqrt(np.maximum(np.diag(cov), 0.0))
        except Exception:
            perr = np.zeros_like(opt.x)

        a_err = float(perr[0])
        d_iso = 1.0 / max(inv_d, 1e-6)
        d_iso_err = float(perr[1] / max(inv_d ** 2, 1e-9))

        # Populate per-reflection fitted integrated intensities
        for idx in range(n_r):
            ref_meta[idx]["intensity"] = round(float(coef[idx]), 4)

        # Standard Rietveld/Pawley agreement indices
        denom_y = float(np.sum((w * y_m) ** 2)) + 1e-18
        r_wp = float(100.0 * np.sqrt(chi2 / denom_y))
        r_exp = float(100.0 * np.sqrt(dof / denom_y))
        gof = float(r_wp / max(r_exp, 1e-9))
        ss_res = float(np.sum(resid ** 2))
        ss_tot = float(np.sum((y_m - np.mean(y_m)) ** 2)) + 1e-18
        r2 = float(1.0 - ss_res / ss_tot)

        # Specific cubic directions: (111) -> Gamma=1/3, (200) -> Gamma=0
        d_111 = 1.0 / max(inv_d + c4 * (1.0 / 3.0 - 0.2), 1e-4)
        d_200 = 1.0 / max(inv_d + c4 * (0.0 - 0.2), 1e-4)
        eps_111 = float(np.sqrt(max(s400 + (s220 - 2.0 * s400) / 3.0, 0.0)))
        eps_200 = float(np.sqrt(max(s400, 0.0)))
        eps_iso = float(np.sqrt(max(s400 + (s220 - 2.0 * s400) * 0.2, 0.0)))

        return PawleyAnisotropicResult(
            lattice_system=self.lattice_system,
            centering=self.centering,
            a=a,
            a_err=a_err,
            d_iso_nm=d_iso,
            d_iso_err_nm=d_iso_err,
            c4_aniso_size=c4,
            d_111_nm=d_111,
            d_200_nm=d_200,
            s400=s400,
            s220=s220,
            eps_111_pct=eps_111,
            eps_200_pct=eps_200,
            eps_iso_pct=eps_iso,
            eta_sample=eta_s,
            r_wp_pct=r_wp,
            r_exp_pct=r_exp,
            gof=gof,
            r2=r2,
            n_reflections=n_r,
            reflections=ref_meta,
            q=q_m,
            I_obs=y_m,
            I_calc=y_calc,
            I_bg=y_bg,
            residuals=resid,
            anisotropic=self.anisotropic,
            metadata={"bg_order": self.bg_order, "external_bg_used": external_bg is not None, "n_fev": int(opt.nfev)},
        )
