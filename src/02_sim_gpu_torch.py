#!/usr/bin/env python3
"""Gate 2 v1.0 simulations. Run with the CUDA-enabled mathmodel Python."""

import ctypes as ct
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import scipy
from scipy.stats import qmc
import torch


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
SEED = 42
BATCH_SIZE = 50_000
VRAM_LIMIT = 2_000_000_000
RK_DT = 0.005
SETTLE_TOL = 0.01
CLAMP_MIN = 1e-5
CLAMP_MAX = 1 - CLAMP_MIN
# Round the lower bound inward so every binary32 state respects the interval.
EM_CLAMP_MIN = float(np.nextafter(np.float32(CLAMP_MIN), np.float32(np.inf)))
EM_CLAMP_MAX = float(np.float32(CLAMP_MAX))
U0 = (0.35, 0.65, 0.25, 0.75)
E_STAR = (0.5, 0.8, 0.0, 1.0)
STATE_NAMES = ("w", "x", "y", "z")
BENCHMARK = {
    "C_g": 4.0, "L_g": 14.0, "F_a": 10.0, "S_a": 2.0, "S_y": 2.0,
    "C_p": 12.0, "M_p": 4.0, "D_p": 8.0, "B": 3.0, "C_y": 3.0,
    "C_a": 5.0, "L_a": 6.0, "k_p": 20.0,
}
SETTLING_DEFINITION = (
    "Earliest recorded RK4 sample with max_i |u_i-E*_i| < 0.01 at that "
    "sample and every subsequent sample through the stated horizon. "
    "Resolution is dt=0.005. Censored values are null in JSON and -1 in NPZ."
)

# Fused stepping keeps [N, 4] PyTorch state tensors on the current CUDA stream.
# PyTorch generates the independent normal increments in short reusable buffers.
# The same SPEC §3.1 drift is instantiated in double (RK4) and float (EM).
KERNELS = r"""
template <typename T> struct State {
    T w, x, y, z;
};

template <typename T> struct Parameters {
    T Cg, Lg, Fa, Sa, Sy, Cp, Mp, Dp, B, Cy, Ca, La, kp;
};

template <typename T> __device__ State<T> mobility(State<T> u) {
    return {u.w * (1-u.w), u.x * (1-u.x), u.y * (1-u.y), u.z * (1-u.z)};
}

template <typename T> __device__ State<T> drift(
    State<T> u, Parameters<T> p, State<T> m
) {
    const T w = u.w, x = u.x, y = u.y, z = u.z;
    const T Fp = T(16) + p.kp * (T(0.8) - x);
    return {
        m.w * (-p.Cg - z*p.Sa + (1-z)*p.Fa + (1-x)*(Fp + p.Lg - y*p.Sy)),
        m.x * (-p.Cp + w*Fp + z*p.Mp + y*z*p.Dp + (1-z)*p.B),
        m.y * (-p.Cy + (1-x)*(z*p.Dp + w*p.Sy)),
        m.z * (-p.Ca + w*(p.Sa+p.Fa) - (1-x)*p.B + y*(1-x)*p.La)
    };
}

__device__ State<double> stage(State<double> u, State<double> du, double h) {
    return {u.w+h*du.w, u.x+h*du.x, u.y+h*du.y, u.z+h*du.z};
}

__device__ double rk4_increment(double a, double b, double c, double d, double h) {
    return (h/6) * (a + 2*b + 2*c + d);
}

__device__ State<double> rk4(State<double> u, Parameters<double> p, double h) {
    const auto a = drift(u, p, mobility(u));
    const auto u2 = stage(u, a, h/2);
    const auto b = drift(u2, p, mobility(u2));
    const auto u3 = stage(u, b, h/2);
    const auto c = drift(u3, p, mobility(u3));
    const auto u4 = stage(u, c, h);
    const auto d = drift(u4, p, mobility(u4));
    return {
        u.w + rk4_increment(a.w,b.w,c.w,d.w,h),
        u.x + rk4_increment(a.x,b.x,c.x,d.x,h),
        u.y + rk4_increment(a.y,b.y,c.y,d.y,h),
        u.z + rk4_increment(a.z,b.z,c.z,d.z,h)
    };
}

__device__ bool inside_tolerance(State<double> u, double tolerance) {
    return fabs(u.w-0.5) < tolerance && fabs(u.x-0.8) < tolerance
        && fabs(u.y) < tolerance && fabs(u.z-1.0) < tolerance;
}

extern "C" __global__ void ode_steps(
    State<double>* states, const Parameters<double>* params, int n, double h,
    int offset, int steps, State<double>* history, int* first_inside,
    int* last_outside, double tolerance
) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    auto u = states[i];
    const auto p = params[i];
    int first = first_inside ? first_inside[i] : -1;
    int last = last_outside ? last_outside[i] : -1;
    for (int s = 1; s <= steps; ++s) {
        u = rk4(u, p, h);
        if (history) history[(offset+s)*n+i] = u;
        if (first_inside) {
            if (inside_tolerance(u, tolerance)) {
                if (first < 0) first = offset+s;
            } else {
                last = offset+s;
            }
        }
    }
    states[i] = u;
    if (first_inside) {
        first_inside[i] = first;
        last_outside[i] = last;
    }
}

__device__ float em_component(float u, float f, float m, float h,
                              float scale, float normal, float lower, float upper) {
    const float next = u + h*f + scale*m*normal;
    // Ordered comparisons preserve NaNs so export validation can detect them.
    return next < lower ? lower : (next > upper ? upper : next);
}

extern "C" __global__ void sde_steps(
    State<float>* states, const Parameters<float>* params, const float* sigmas,
    const State<float>* normals, int n, float h, float sqrt_h, int steps,
    float lower, float upper
) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    auto u = states[i];
    const auto p = params[i];
    const float scale = sigmas[i]*sqrt_h;
    for (int s = 0; s < steps; ++s) {
        const auto m = mobility(u);
        const auto f = drift(u, p, m);
        const auto r = normals[s*n+i];
        u = {
            em_component(u.w,f.w,m.w,h,scale,r.w,lower,upper),
            em_component(u.x,f.x,m.x,h,scale,r.x,lower,upper),
            em_component(u.y,f.y,m.y,h,scale,r.y,lower,upper),
            em_component(u.z,f.z,m.z,h,scale,r.z,lower,upper)
        };
    }
    states[i] = u;
}
"""


def cuda_check(status, operation):
    if status:
        raise RuntimeError(f"{operation} failed (CUDA error {status})")


class CudaStepper:
    """Compile the fused kernels with the NVRTC runtime bundled with PyTorch."""

    def __init__(self):
        self.device = torch.device("cuda:0")
        torch.cuda.set_device(self.device)
        torch.empty(1, device=self.device)
        if hasattr(ct, "WinDLL"):
            self.driver = ct.WinDLL("nvcuda.dll")
            library_dir = Path(torch.__file__).parent / "lib"
            (nvrtc_path,) = library_dir.glob("nvrtc64_*_0.dll")
            nvrtc = ct.CDLL(str(nvrtc_path))
        else:
            self.driver = ct.CDLL("libcuda.so.1")
            nvrtc = ct.CDLL("libnvrtc.so.12")

        program = ct.c_void_p()
        cuda_check(nvrtc.nvrtcCreateProgram(
            ct.byref(program), KERNELS.encode(), b"gate2.cu", 0, None, None,
        ), "nvrtcCreateProgram")
        try:
            major, minor = torch.cuda.get_device_capability(self.device)
            options = (ct.c_char_p * 2)(
                f"--gpu-architecture=compute_{major}{minor}".encode(), b"--std=c++17",
            )
            status = nvrtc.nvrtcCompileProgram(program, len(options), options)
            if status:
                length = ct.c_size_t()
                cuda_check(nvrtc.nvrtcGetProgramLogSize(program, ct.byref(length)),
                           "nvrtcGetProgramLogSize")
                log = ct.create_string_buffer(length.value)
                cuda_check(nvrtc.nvrtcGetProgramLog(program, log), "nvrtcGetProgramLog")
                raise RuntimeError(log.value.decode())
            length = ct.c_size_t()
            cuda_check(nvrtc.nvrtcGetPTXSize(program, ct.byref(length)), "nvrtcGetPTXSize")
            ptx = ct.create_string_buffer(length.value)
            cuda_check(nvrtc.nvrtcGetPTX(program, ptx), "nvrtcGetPTX")
            self.module = ct.c_void_p()
            cuda_check(self.driver.cuModuleLoadData(ct.byref(self.module), ptx),
                       "cuModuleLoadData")
        finally:
            cuda_check(nvrtc.nvrtcDestroyProgram(ct.byref(program)), "nvrtcDestroyProgram")

        self.ode_kernel = self.function(b"ode_steps")
        self.sde_kernel = self.function(b"sde_steps")

    def function(self, name):
        handle = ct.c_void_p()
        cuda_check(self.driver.cuModuleGetFunction(ct.byref(handle), self.module, name),
                   "cuModuleGetFunction")
        return handle

    def launch(self, kernel, n, *arguments):
        pointers = (ct.c_void_p * len(arguments))(*(ct.addressof(x) for x in arguments))
        stream = ct.c_void_p(torch.cuda.current_stream(self.device).cuda_stream)
        block = 128
        cuda_check(self.driver.cuLaunchKernel(
            kernel, (n + block - 1) // block, 1, 1, block, 1, 1, 0,
            stream, pointers, None,
        ), "cuLaunchKernel")

    def ode(self, initial, parameters, horizon, *, save_history=False, settling=False):
        steps = round(horizon / RK_DT)
        n = len(initial)
        states = torch.tensor(initial, dtype=torch.float64, device=self.device)
        params = torch.as_tensor(parameters, dtype=torch.float64, device=self.device)
        history = first = last = None
        if save_history:
            history = torch.empty((steps + 1, n, 4), dtype=states.dtype, device=self.device)
            history[0] = states
        if settling:
            target = states.new_tensor(E_STAR)
            inside = (states - target).abs().amax(dim=1) < SETTLE_TOL
            first = torch.where(inside, 0, -1).to(torch.int32)
            last = torch.where(inside, -1, 0).to(torch.int32)
        for offset in range(0, steps, 250):
            self.launch(
                self.ode_kernel, n, pointer(states), pointer(params), ct.c_int(n),
                ct.c_double(RK_DT), ct.c_int(offset), ct.c_int(min(250, steps-offset)),
                pointer(history), pointer(first), pointer(last), ct.c_double(SETTLE_TOL),
            )
        if save_history:
            return history.cpu().numpy()
        terminal = states.cpu().numpy()
        if settling:
            first_index = first.cpu().numpy()
            last_index = last.cpu().numpy()
            return terminal, np.where(first_index >= 0, first_index * RK_DT, -1.0), np.where(
                last_index < steps, (last_index + 1) * RK_DT, -1.0,
            )
        return terminal

    def sde(self, parameters, sigmas, horizon, dt, *, snapshots=None):
        n = len(sigmas)
        states = torch.tensor(U0, dtype=torch.float32, device=self.device).repeat(n, 1)
        params = torch.as_tensor(parameters, dtype=states.dtype, device=self.device)
        sigma = torch.as_tensor(sigmas, dtype=states.dtype, device=self.device)
        steps = round(horizon / dt)
        block_steps = 100
        noise = torch.empty((block_steps, n, 4), dtype=states.dtype, device=self.device)
        if snapshots is not None:
            snapshots(states)
        for offset in range(0, steps, block_steps):
            count = min(block_steps, steps - offset)
            torch.randn(noise[:count].shape, out=noise[:count])
            self.launch(
                self.sde_kernel, n, pointer(states), pointer(params), pointer(sigma),
                pointer(noise), ct.c_int(n), ct.c_float(dt), ct.c_float(math.sqrt(dt)),
                ct.c_int(count), ct.c_float(EM_CLAMP_MIN), ct.c_float(EM_CLAMP_MAX),
            )
            if snapshots is not None:
                snapshots(states)
        terminal = states.cpu().numpy()
        if not np.isfinite(terminal).all() or terminal.min() < CLAMP_MIN or terminal.max() > CLAMP_MAX:
            raise RuntimeError("Euler–Maruyama produced a nonfinite or out-of-bounds state")
        return terminal


def pointer(tensor):
    return ct.c_void_p(tensor.data_ptr() if tensor is not None else None)


def parameter_rows(n, **changes):
    rows = np.tile(list(BENCHMARK.values()), (n, 1))
    names = list(BENCHMARK)
    for name, values in changes.items():
        rows[:, names.index(name)] = values
    return rows


def times(horizon, dt=RK_DT):
    return np.arange(round(horizon / dt) + 1) * dt


def terminal_error(states):
    return np.abs(states - E_STAR).max(axis=-1)


def trace_summary(trace, time):
    error = terminal_error(trace)
    outside = np.flatnonzero(error >= SETTLE_TOL)
    settle_index = outside[-1] + 1 if len(outside) else 0
    first_inside = np.flatnonzero(error < SETTLE_TOL)
    extrema = {}
    for name, segment in (("full", trace), ("last_5_time_units", trace[time >= time[-1]-5])):
        low, high = segment.min(axis=0), segment.max(axis=0)
        extrema[name] = {
            "min": low.tolist(), "max": high.tolist(),
            "half_peak_to_peak_amplitude": ((high-low)/2).tolist(),
        }
    return {
        "initial_state": trace[0].tolist(), "final_state": trace[-1].tolist(),
        "terminal_linf_error": float(error[-1]), "extrema": extrema,
        "settling_time": float(time[settle_index]) if settle_index < len(time) else None,
        "first_entry_time": float(time[first_inside[0]]) if len(first_inside) else None,
    }


def exp1(gpu, data):
    horizon = 15.0
    time = times(horizon)
    gains = np.array([0.0, 20.0])
    manifold_initial = (*U0[:2], 0.0, 1.0)
    initial = np.array([U0, U0, manifold_initial, manifold_initial])
    traces = gpu.ode(initial, parameter_rows(4, k_p=np.tile(gains, 2)),
                     horizon, save_history=True).transpose(1, 0, 2)
    interior, manifold = traces[:2], traces[2:]
    if not (np.all(manifold[..., 2] == 0) and np.all(manifold[..., 3] == 1)):
        raise RuntimeError("RK4 failed to preserve the exact invariant manifold")
    w, x = manifold[..., 0], manifold[..., 1]
    h = 8*np.log(w*(1-w)) + 24*np.log(x) + 6*np.log1p(-x)
    delta = h - h[:, :1]
    drift = np.abs(delta).max(axis=1)
    conservation_tolerance = 1e-7
    if drift[0] >= conservation_tolerance:
        raise RuntimeError(f"Static first integral drift {drift[0]:g} exceeds tolerance")
    data.update(exp1_time=time, exp1_kp=gains, exp1_interior_states=interior,
                exp1_manifold_states=manifold, exp1_manifold_H=h, exp1_manifold_delta_H=delta)
    return {
        "dt": RK_DT, "horizon": horizon, "settling_definition": SETTLING_DEFINITION,
        "interior": [dict(k_p=float(kp), **trace_summary(u, time))
                     for kp, u in zip(gains, interior)],
        "manifold": [
            dict(k_p=float(kp), **trace_summary(u, time), initial_H=float(h[i, 0]),
                 final_H=float(h[i, -1]), final_delta_H=float(delta[i, -1]),
                 max_abs_delta_H=float(drift[i]), min_delta_H=float(delta[i].min()),
                 max_delta_H=float(delta[i].max()),
                 decreases_over_1e_12=int((np.diff(h[i]) < -1e-12).sum()))
            for i, (kp, u) in enumerate(zip(gains, manifold))
        ],
        "static_max_abs_H_drift_tolerance": conservation_tolerance,
        "static_H_conservation_passed": True,
    }


def exp2(gpu, data):
    horizon, display_horizon = 60.0, 20.0
    time = times(horizon)
    display_end = round(display_horizon/RK_DT) + 1
    gains = np.array([0.0, 5.0, 10.0, 20.0, 30.0])
    basin_grid = ([0.2, 0.8], [0.2, 0.5, 0.8], [0.2, 0.8], [0.2, 0.8])
    basin_initial = np.array(list(itertools.product(*basin_grid)))
    initial = np.concatenate([np.tile(U0, (len(gains), 1)), basin_initial])
    params = parameter_rows(len(initial), k_p=np.r_[gains, np.full(len(basin_initial), 20)])
    trajectories = gpu.ode(initial, params, horizon, save_history=True).transpose(1, 0, 2)
    sweep = trajectories[:len(gains)]
    basin = trajectories[len(gains):]
    gain_results = [
        {"k_p": float(kp), "through_20": trace_summary(u[:display_end], time[:display_end]),
         "through_60": trace_summary(u, time)}
        for kp, u in zip(gains, sweep)
    ]
    basin_results = [trace_summary(u, time) for u in basin]
    settled = [r["settling_time"] for r in basin_results if r["settling_time"] is not None]
    if len(settled) != len(basin_initial):
        raise RuntimeError(f"Only {len(settled)}/{len(basin_initial)} basin trajectories settled")
    data.update(exp2_time=time, exp2_kp=gains, exp2_sweep_states=sweep,
                exp2_basin_initial=basin_initial, exp2_basin_states=basin,
                exp2_basin_settling_time=np.array(settled))
    return {
        "dt": RK_DT, "horizon": horizon, "display_horizon": display_horizon,
        "settling_definition": SETTLING_DEFINITION, "sweep": gain_results,
        "basin": {"k_p": 20.0, "count": len(basin_results), "settled": len(settled),
                  "settling_time_range": [min(settled), max(settled)],
                  "max_terminal_linf_error": max(r["terminal_linf_error"] for r in basin_results),
                  "trajectories": basin_results},
    }


def terminal_sde_metrics(states):
    states64 = states.astype(np.float64)
    y, z = states64[:, 2:].T
    moment = (1-z)**2
    z_success = z > 0.9
    y_low = y < 0.1
    n = len(z)
    lower, upper = np.quantile(states64, [0.025, 0.975], axis=0)
    return {
        "means": states64.mean(axis=0).tolist(),
        "std": states64.std(axis=0, ddof=1).tolist(),
        "q025": lower.tolist(), "q975": upper.tolist(),
        "p_z_gt_0_9": float(z_success.mean()),
        "p_y_lt_0_1": float(y_low.mean()),
        "mean_z_deficit_sq": float(moment.mean()),
        "se_p_z_gt_0_9": float(z_success.std(ddof=1)/math.sqrt(n)),
        "se_mean_z_deficit_sq": float(moment.std(ddof=1)/math.sqrt(n)),
        "p_z_at_upper_clamp": float((z == EM_CLAMP_MAX).mean()),
        "p_y_at_lower_clamp": float((y == EM_CLAMP_MIN).mean()),
    }


def exp3(gpu, data):
    dt, horizon, n = 0.002, 20.0, 10_000
    band_sigmas = np.array([0, 0.2, 0.5, 0.85, 0.90, 1.0, 1.1, 1.2])
    fine_sigmas = np.arange(31) / 20.0
    band_time = times(horizon, 100*dt)
    bands, ensemble, fine = [], [], []
    quantiles = torch.tensor([0.025, 0.975], dtype=torch.float32, device=gpu.device)
    for levels, results, save_bands in ((band_sigmas, ensemble, True), (fine_sigmas, fine, False)):
        levels_per_batch = BATCH_SIZE // n
        for start in range(0, len(levels), levels_per_batch):
            group = levels[start:start + levels_per_batch]
            snapshots = []

            def save(states):
                grouped = states.view(len(group), n, 4)
                bounds = torch.quantile(grouped, quantiles, dim=1)
                mean = grouped.mean(dim=1, dtype=torch.float64)
                snapshots.append(torch.cat((mean[None], bounds), dim=0))

            terminal = gpu.sde(parameter_rows(len(group)*n), np.repeat(group, n), horizon,
                               dt, snapshots=save if save_bands else None)
            if save_bands:
                # [statistic, level, time, component]
                bands.append(torch.stack(snapshots, dim=2).cpu().numpy())
            for index, sigma in enumerate(group):
                rows = terminal[index*n:(index+1)*n]
                results.append(dict(sigma=float(sigma), **terminal_sde_metrics(rows)))
            print(f"  Exp 3 {'bands' if save_bands else 'fine sweep'} {start+len(group)}/{len(levels)}",
                  flush=True)

    mean, q025, q975 = np.concatenate(bands, axis=1)
    data.update(exp3_band_time=band_time, exp3_band_sigma=band_sigmas,
                exp3_band_mean=mean, exp3_band_q025=q025, exp3_band_q975=q975,
                exp3_fine_sigma=fine_sigmas, exp3_fine_terminal_means=np.array([r["means"] for r in fine]))
    for metric in ("p_z_gt_0_9", "p_y_lt_0_1", "mean_z_deficit_sq",
                   "se_p_z_gt_0_9", "se_mean_z_deficit_sq", "p_z_at_upper_clamp"):
        data[f"exp3_fine_{metric}"] = np.array([row[metric] for row in fine])
    floor_crossings = [r["sigma"] for r in fine if r["p_z_gt_0_9"] < 0.99]
    return {
        "k_p": BENCHMARK["k_p"], "dt": dt, "horizon": horizon, "paths_per_sigma": n,
        "ensemble_paths": len(band_sigmas)*n, "fine_sweep_paths": len(fine_sigmas)*n,
        "band_record_interval": 100*dt,
        "band_definition": "Pointwise cross-path 2.5th and 97.5th percentiles",
        "noise": "Independent Gaussian increments for every path, step and state component",
        "ensemble": ensemble, "fine_sweep": fine,
        "first_sampled_sigma_with_p_z_below_0_99": floor_crossings[0] if floor_crossings else None,
    }


def exp4(gpu, data):
    side, n = 200, 32
    kp = np.linspace(0.0, 30.0, side)
    sigma = np.linspace(0.0, 1.4, side)
    kp_grid, sigma_grid = np.meshgrid(kp, sigma)
    map_a = np.empty((side*side, 4))
    cells_per_batch = BATCH_SIZE // n
    for start in range(0, side*side, cells_per_batch):
        stop = min(start + cells_per_batch, side*side)
        batch_kp = np.repeat(kp_grid.ravel()[start:stop], n)
        batch_sigma = np.repeat(sigma_grid.ravel()[start:stop], n)
        terminal = gpu.sde(parameter_rows(len(batch_kp), k_p=batch_kp), batch_sigma, 15.0, 0.005)
        x = terminal[:, 1].astype(np.float64).reshape(-1, n)
        z = terminal[:, 3].astype(np.float64).reshape(-1, n)
        z_good = z > 0.9
        map_a[start:stop] = np.column_stack((z_good.mean(axis=1), x.mean(axis=1),
                                             z.mean(axis=1), (z_good & (abs(x-0.8) < 0.1)).mean(axis=1)))
        if stop == side*side or (start // cells_per_batch + 1) % 5 == 0:
            print(f"  Exp 4 Map A {stop}/{side*side} cells", flush=True)
    p_z, mean_x, mean_z, composite = map_a.reshape(side, side, 4).transpose(2, 0, 1)
    data.update(exp4a_kp=kp, exp4a_sigma=sigma, exp4a_p_z_gt_0_9=p_z,
                exp4a_mean_x=mean_x, exp4a_mean_z=mean_z, exp4a_governance_success=composite)

    w0 = np.linspace(0.05, 0.95, side)
    x0 = np.linspace(0.05, 0.95, side)
    w_grid, x_grid = np.meshgrid(w0, x0)
    initial = np.column_stack((w_grid.ravel(), x_grid.ravel(),
                               np.full(side*side, U0[2]), np.full(side*side, U0[3])))
    terminal, entry, settling = gpu.ode(initial, parameter_rows(len(initial)), 20.0, settling=True)
    settle_map = settling.reshape(side, side)
    entry_map = entry.reshape(side, side)
    error_map = terminal_error(terminal).reshape(side, side)
    censored = settle_map < 0
    settled = settle_map[~censored]
    data.update(exp4b_w0=w0, exp4b_x0=x0, exp4b_settling_time=settle_map,
                exp4b_first_entry_time=entry_map, exp4b_terminal_linf_error=error_map,
                exp4b_censored=censored, exp4b_terminal_states=terminal.reshape(side, side, 4))
    slow_row, slow_col = np.unravel_index(settle_map.argmax(), settle_map.shape)
    zero_noise_flips = np.flatnonzero(np.diff(composite[0]))
    sigma_band = (sigma >= 0.85) & (sigma <= 0.95)
    kp_band = (kp >= 20.0) & (kp <= 30.0)
    band = np.ix_(sigma_band, kp_band)
    adjacent = np.abs(np.diff(settle_map, axis=0))
    adjacent[censored[1:] | censored[:-1]] = 0
    row, col = np.unravel_index(adjacent.argmax(), adjacent.shape)
    return {
        "map_a": {
            "grid_shape": [side, side], "row_axis": "sigma", "column_axis": "k_p",
            "k_p_range": [float(kp.min()), float(kp.max())],
            "sigma_range": [float(sigma.min()), float(sigma.max())],
            "paths_per_cell": n, "total_paths": side*side*n, "horizon": 15.0, "dt": 0.005,
            "governance_success_event": "abs(x(T)-0.8) < 0.1 and z(T) > 0.9",
            "outcomes": {
                name: {"min": float(grid.min()), "mean": float(grid.mean()), "max": float(grid.max())}
                for name, grid in (("p_z_gt_0_9", p_z), ("mean_x", mean_x),
                                   ("mean_z", mean_z), ("governance_success", composite))
            },
            "cells_governance_success_ge_0_9": int((composite >= 0.9).sum()),
            "zero_noise_governance_switch_brackets_k_p": kp[np.c_[zero_noise_flips, zero_noise_flips+1]].tolist(),
            "band_sigma_0_85_to_0_95_kp_20_to_30": {
                "cells": int(composite[band].size), "p_z_gt_0_9": float(p_z[band].mean()),
                "governance_success": float(composite[band].mean()),
            },
        },
        "map_b": {
            "grid_shape": [side, side], "row_axis": "x_0", "column_axis": "w_0",
            "w0_range": [float(w0.min()), float(w0.max())],
            "x0_range": [float(x0.min()), float(x0.max())], "y0": U0[2], "z0": U0[3],
            "k_p": BENCHMARK["k_p"], "sigma": 0.0, "horizon": 20.0, "dt": RK_DT,
            "settling_definition": SETTLING_DEFINITION,
            "settled_cells": int(len(settled)), "censored_cells": int(censored.sum()),
            "settling_time_min_median_max": [float(settled.min()), float(np.median(settled)),
                                            float(settled.max())],
            "max_terminal_linf_error": float(error_map.max()),
            "slowest_settled_initial_w0_x0": [float(w0[slow_col]), float(x0[slow_row])],
            "cells_with_exit_after_first_entry": int(((entry_map >= 0) & (entry_map != settle_map)).sum()),
            "largest_adjacent_jump_along_x0": {
                "w0": float(w0[col]), "x0_pair": x0[row:row+2].tolist(),
                "settling_time_pair": settle_map[row:row+2, col].tolist(),
                "terminal_error_pair": error_map[row:row+2, col].tolist(),
            },
        },
    }


def jansen(a, b, ab):
    variance = np.var(np.concatenate((a, b)), axis=0, ddof=1)
    total = np.mean((a[:, None, :] - ab)**2, axis=0) / (2*variance)
    first = 1 - np.mean((b[:, None, :] - ab)**2, axis=0) / (2*variance)
    return first, total


def exp5(gpu, data):
    names = ("C_g", "F_a", "S_a", "C_p", "M_p", "D_p", "B", "C_a", "k_p")
    n = 4096
    d = len(names)
    benchmark = np.array([BENCHMARK[name] for name in names])
    low = np.round(benchmark*0.8, 12)
    high = np.round(benchmark*1.2, 12)
    design = qmc.Sobol(d=2*d, scramble=True, seed=SEED).random_base2(int(math.log2(n)))
    a, b = np.split(qmc.scale(design, np.tile(low, 2), np.tile(high, 2)), 2, axis=1)
    ab = np.broadcast_to(a[:, None, :], (n, d, d)).copy()
    indices = np.arange(d)
    ab[:, indices, indices] = b
    inputs = np.concatenate((a, b, ab.reshape(-1, d)))
    params = parameter_rows(len(inputs), **dict(zip(names, inputs.T)))
    terminal = gpu.ode(np.tile(U0, (len(params), 1)), params, 15.0)
    outcomes = terminal[:, [1, 3]]
    a_y, b_y = outcomes[:n], outcomes[n:2*n]
    ab_y = outcomes[2*n:].reshape(n, d, 2)
    first, total = jansen(a_y, b_y, ab_y)
    center = np.concatenate((a_y, b_y)).mean(axis=0)
    variance = np.var(np.concatenate((a_y, b_y)), axis=0, ddof=1)
    saltelli_first = np.mean((b_y-center)[:, None] * (ab_y-a_y[:, None]), axis=0) / variance

    n_bootstrap = 512
    rng = np.random.default_rng(SEED)
    replicates = np.empty((n_bootstrap, 2, d, 2))
    for i in range(n_bootstrap):
        rows = rng.integers(n, size=n)
        replicates[i] = jansen(a_y[rows], b_y[rows], ab_y[rows])
    confidence = np.quantile(replicates, [0.025, 0.975], axis=0).transpose(1, 2, 3, 0)
    data.update(exp5_parameters=np.array(names), exp5_output_names=np.array(["x(T)", "z(T)"]),
                exp5_ranges=np.column_stack((low, high)), exp5_S1=first, exp5_ST=total,
                exp5_S1_saltelli=saltelli_first, exp5_S1_ci95=confidence[0],
                exp5_ST_ci95=confidence[1], exp5_inputs_A=a, exp5_inputs_B=b,
                exp5_outcomes_A=a_y, exp5_outcomes_B=b_y, exp5_outcomes_AB=ab_y)
    outputs = {}
    for j, name in enumerate(("x(T)", "z(T)")):
        values = np.r_[a_y[:, j], b_y[:, j]]
        outputs[name] = {
            "mean": float(values.mean()), "variance": float(variance[j]),
            "quantiles_025_50_975": np.quantile(values, [0.025, 0.5, 0.975]).tolist(),
            "min_max": [float(values.min()), float(values.max())],
            "ranking_by_ST": [names[i] for i in np.argsort(-total[:, j])],
            "sum_ST": float(total[:, j].sum()), "sum_S1": float(first[:, j].sum()),
            "indices": {
                parameter: {"S1": float(first[i, j]), "ST": float(total[i, j]),
                            "S1_saltelli": float(saltelli_first[i, j]),
                            "S1_ci95": confidence[0, i, j].tolist(),
                            "ST_ci95": confidence[1, i, j].tolist()}
                for i, parameter in enumerate(names)
            },
        }
    return {
        "horizon": 15.0, "dt": RK_DT, "base_samples": n, "model_evaluations": len(inputs),
        "design": "Scrambled 18-dimensional Sobol net split into A and B; nine A_B(i) hybrids",
        "estimator": "Jansen S1 and ST using pooled A/B variance (ddof=1); centered Saltelli S1 cross-check",
        "bootstrap": {
            "replicates": n_bootstrap,
            "method": "Paired base-row percentile bootstrap; descriptive intervals for one scrambled net",
        },
        "ranges": {name: [float(lo), float(hi)] for name, lo, hi in zip(names, low, high)},
        "pooled_A_B_terminal_x_z_correlation": float(np.corrcoef(np.r_[a_y, b_y].T)[0, 1]),
        "outputs": outputs,
    }


def sobol_table(data):
    lines = [
        r"\begin{table}[htbp]", r"\centering",
        r"\caption{Jansen first-order and total-effect Sobol indices for terminal watermarking compliance and objective auditing ($T=15$, $N=4096$ base samples).}",
        r"\label{tab:sobol_sensitivity}", r"\small", r"\begin{tabular}{lrrrr}", r"\toprule",
        r" & \multicolumn{2}{c}{$x(T)$} & \multicolumn{2}{c}{$z(T)$} \\",
        r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}",
        r"Parameter & $S_1$ & $S_T$ & $S_1$ & $S_T$ \\", r"\midrule",
    ]
    first, total = data["exp5_S1"], data["exp5_ST"]
    for i, name in enumerate(data["exp5_parameters"]):
        values = (first[i, 0], total[i, 0], first[i, 1], total[i, 1])
        lines.append(f"${name}$ & " + " & ".join(f"{value:.4f}" for value in values) + r" \\")
    lines.extend([
        r"\bottomrule", r"\end{tabular}\par\smallskip",
        r"\footnotesize Negative $S_1$ estimates are retained as sampling estimates near zero.",
        r"\end{table}",
    ])
    return "\n".join(lines) + "\n"


@torch.inference_mode()
def main():
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is unavailable in this execution environment")
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    math_path = OUT / "math_verified.json"
    math_verification = json.loads(math_path.read_text(encoding="utf-8"))
    if (math_verification["spec_version"] != "v1.0"
            or tuple(math_verification["E_star"]) != E_STAR
            or not all(math_verification[key] for key in (
                "all_16_vertices_unstable_kp0", "all_16_vertices_unstable_kp20",
                "static_first_integral_H_dot_zero"))
            or math_verification["lyapunov_P_min_eig_kp20"] <= 0):
        raise RuntimeError("Gate 1 symbolic verification does not match the baseline")

    wall_start = perf_counter()
    gpu = CudaStepper()
    gpu_name = torch.cuda.get_device_name(gpu.device)
    print(f"CUDA ready: {gpu_name} (PyTorch {torch.__version__}, CUDA {torch.version.cuda})", flush=True)
    data = {}
    metrics = {"math_verification": math_verification}
    timings = {}
    runs = (
        ("exp1_static_vs_dynamic", exp1), ("exp2_kp_sweep", exp2),
        ("exp3_noise_transition", exp3), ("exp4_phase_diagrams", exp4), ("exp5_sobol", exp5),
    )
    for name, experiment in runs:
        print(f"Starting {name}", flush=True)
        torch.cuda.reset_peak_memory_stats(gpu.device)
        start = perf_counter()
        metrics[name] = experiment(gpu, data)
        torch.cuda.synchronize(gpu.device)
        measurements = {
            "wall_seconds": perf_counter() - start,
            "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(gpu.device),
            "peak_cuda_reserved_bytes": torch.cuda.max_memory_reserved(gpu.device),
        }
        if measurements["peak_cuda_reserved_bytes"] >= VRAM_LIMIT:
            raise RuntimeError(f"{name} exceeded the CUDA allocator budget")
        timings[name] = measurements
        print(f"Finished {name}: {measurements}", flush=True)

    for key, value in data.items():
        if np.issubdtype(value.dtype, np.number) and not np.isfinite(value).all():
            raise RuntimeError(f"Nonfinite values in {key}")
    metrics["meta"] = {
        "spec_version": "v1.0", "seed": SEED, "gpu": gpu_name, "torch": str(torch.__version__),
        "cuda": torch.version.cuda, "scipy": scipy.__version__, "numpy": np.__version__,
        "benchmark_parameters": BENCHMARK, "initial_state": list(U0), "E_star": list(E_STAR),
        "state_order": list(STATE_NAMES), "max_batch_size": BATCH_SIZE,
        "ode_method": "Classical RK4, binary64, without clamping",
        "sde_method": "Euler–Maruyama, binary32 stepping, per-step clamp, isotropic multiplicative noise",
        "sde_clamp": [CLAMP_MIN, CLAMP_MAX], "binary32_clamp": [EM_CLAMP_MIN, EM_CLAMP_MAX],
        "settling_definition": SETTLING_DEFINITION,
        "experiment_runtime": timings,
        "peak_cuda_allocated_bytes": max(t["peak_cuda_allocated_bytes"] for t in timings.values()),
        "peak_cuda_reserved_bytes": max(t["peak_cuda_reserved_bytes"] for t in timings.values()),
        "wall_seconds_through_simulation": perf_counter()-wall_start,
        "array_axes": {
            "exp1_states": ["k_p", "time", "state"],
            "exp1_manifold_H": ["k_p", "time"],
            "exp2_sweep_states": ["k_p", "time", "state"],
            "exp2_basin_states": ["initial_condition", "time", "state"],
            "exp3_bands": ["sigma", "time", "state"],
            "exp4a_grids": ["sigma", "k_p"], "exp4b_grids": ["x_0", "w_0"],
            "exp5_indices": ["parameter", "output"], "exp5_CI": ["parameter", "output", "endpoint"],
        },
        "array_manifest": {key: {"shape": list(value.shape), "dtype": str(value.dtype)}
                           for key, value in data.items()},
    }
    (OUT / "data").mkdir(parents=True, exist_ok=True)
    (OUT / "tables").mkdir(parents=True, exist_ok=True)
    targets = [OUT / "data" / "sim_results.npz", OUT / "tables" / "tab4_sobol_sensitivity.tex",
               OUT / "metrics.json"]
    archive, table, manifest = (p.with_suffix(p.suffix + f".{os.getpid()}.tmp") for p in targets)
    with archive.open("wb") as stream:
        np.savez_compressed(stream, **data)
    table.write_text(sobol_table(data), encoding="utf-8")
    metrics["meta"]["artifact_sha256"] = {
        str(target.relative_to(ROOT).as_posix()): hashlib.sha256(staged.read_bytes()).hexdigest()
        for target, staged in zip(targets, (archive, table))
    }
    manifest.write_text(json.dumps(metrics, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    for staged, target in zip((archive, table, manifest), targets):
        staged.replace(target)
    print(f"Gate 2 exports written in {perf_counter()-wall_start:.2f} s", flush=True)


if __name__ == "__main__":
    main()
