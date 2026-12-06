"""Run revision experiments R1–R4 using PyTorch CUDA double tensors."""

import ctypes as ct
import hashlib
import json
import math
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.integrate import solve_ivp
from scipy.special import expit, logit
from scipy.stats import beta, norm
import torch


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BASELINE = ROOT / "outputs" / "metrics.json"
BASELINE_ARRAYS = ROOT / "outputs" / "data" / "sim_results.npz"
THEORY = HERE / "theory_v12_verified.json"
SEED = 42
BATCH_SIZE = 50_000
NOISE_BLOCK_STEPS = 100
VRAM_LIMIT = 2_000_000_000
U0 = np.array([0.35, 0.65, 0.25, 0.75])
BENCHMARK = dict(C_g=4., L_g=14., F_a=10., S_a=2., S_y=2., C_p=12.,
                 M_p=4., D_p=8., B=3., C_y=3., C_a=5., L_a=6., k_p=20.)
NORMAL_975 = norm.ppf(0.975)
SAFETY_TARGET = 0.90

# Fuse the time loop in the same NVRTC CUDA runtime used by the baseline.
# These constants are the SPEC benchmark, verified against the loaded baseline
# before stepping and against an unfused, parameterized PyTorch reference.
KERNEL = r"""
struct State { double w, x, y, z; };
struct SigmoidPair { double positive, negative; };

__device__ SigmoidPair sigmoid_pair(double v) {
    // Both sigmoid(v) and sigmoid(-v), with an exponent that is never positive.
    // The small member is evaluated directly even when the other rounds to 1.
    const double e = exp(-fabs(v));
    const double large = 1.0 / (1.0 + e);
    const double small = e * large;
    return v >= 0 ? SigmoidPair{large, small} : SigmoidPair{small, large};
}

__device__ State add(State a, State b) {
    return {a.w+b.w, a.x+b.x, a.y+b.y, a.z+b.z};
}

__device__ double magnitude(State v) {
    return fmax(fmax(fabs(v.w), fabs(v.x)), fmax(fabs(v.y), fabs(v.z)));
}

__device__ double auditor_face(double w, double qx, double half_variance) {
    return 5.0 - 12.0*w + 3.0*qx - half_variance;
}

extern "C" __global__ void step_logits(
    State* logits, const double* gains, const double* sigmas,
    const State* brownian, double* peak, double* integrals,
    int n, int fine_steps, int stride, double h, int integrate_face
) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    State v = logits[i];
    const double kp = gains[i], sigma = sigmas[i];
    const double variance = sigma*sigma;
    double max_abs = peak[i];
    double face_sum = 0.0, face_start = 0.0;
    for (int s = 0; s < fine_steps; s += stride) {
        const double w = sigmoid_pair(v.w).positive;
        const auto x = sigmoid_pair(v.x);
        const double y = sigmoid_pair(v.y).positive;
        const auto z = sigmoid_pair(v.z);
        const double fp = 16.0 + kp*(0.8 - x.positive);
        State dw = brownian[s*n+i];
        if (stride >= 2) dw = add(dw, brownian[(s+1)*n+i]);
        if (stride == 4) dw = add(dw, add(brownian[(s+2)*n+i], brownian[(s+3)*n+i]));
        if (integrate_face) {
            const double face = auditor_face(w, x.negative, 0.5*variance);
            if (s == 0) face_start = face;
            face_sum += face;
        }
        const double aw = -4.0 - 2.0*z.positive + 10.0*z.negative
                        + x.negative*(fp + 14.0 - 2.0*y);
        const double ax = -12.0 + w*fp + 4.0*z.positive
                        + 8.0*y*z.positive + 3.0*z.negative;
        const double ay = -3.0 + x.negative*(8.0*z.positive + 2.0*w);
        const double az = -5.0 + 12.0*w + x.negative*(6.0*y - 3.0);
        v.w += h*(aw + variance*(w - 0.5)) + sigma*dw.w;
        v.x += h*(ax + variance*(x.positive - 0.5)) + sigma*dw.x;
        v.y += h*(ay + variance*(y - 0.5)) + sigma*dw.y;
        v.z += h*(az + variance*(z.positive - 0.5)) + sigma*dw.z;
        max_abs = fmax(max_abs, magnitude(v));
    }
    if (integrate_face) {
        const double face_end = auditor_face(
            sigmoid_pair(v.w).positive, sigmoid_pair(v.x).negative, 0.5*variance);
        integrals[i] += h*(face_sum + 0.5*(face_end - face_start));
    }
    peak[i] = max_abs;
    logits[i] = v;
}
"""


def cuda_check(status, operation):
    if status:
        raise RuntimeError(f"{operation} failed (CUDA status {status})")


def pointer(tensor):
    return ct.c_void_p(tensor.data_ptr())


class LogitCUDA:
    """Step CUDA float64 tensors with Brownian increments drawn by PyTorch."""

    def __init__(self):
        self.device = torch.device("cuda:0")
        torch.cuda.set_device(self.device)
        self.initial = self.tensor(logit(U0))
        self.driver = ct.WinDLL("nvcuda.dll")
        library_dir = Path(torch.__file__).parent / "lib"
        (library,) = library_dir.glob("nvrtc64_*_0.dll")
        nvrtc = ct.CDLL(str(library))
        program = ct.c_void_p()
        cuda_check(nvrtc.nvrtcCreateProgram(ct.byref(program), KERNEL.encode(),
                                          b"logit_sde.cu", 0, None, None),
                   "nvrtcCreateProgram")
        try:
            major, minor = torch.cuda.get_device_capability(self.device)
            options = (ct.c_char_p * 2)(f"--gpu-architecture=compute_{major}{minor}".encode(),
                                      b"--std=c++17")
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
        self.kernel = ct.c_void_p()
        cuda_check(self.driver.cuModuleGetFunction(ct.byref(self.kernel), self.module,
                                                 b"step_logits"), "cuModuleGetFunction")

    def tensor(self, values):
        return torch.as_tensor(values, device=self.device, dtype=torch.float64)

    def step(self, v, kp, sigma, dw, peak, face, stride, dt, integrate_face):
        n = len(v)
        args = (pointer(v), pointer(kp), pointer(sigma), pointer(dw), pointer(peak),
                pointer(face), ct.c_int(n), ct.c_int(len(dw)), ct.c_int(stride),
                ct.c_double(dt * stride), ct.c_int(integrate_face))
        argv = (ct.c_void_p * len(args))(*(ct.addressof(arg) for arg in args))
        stream = ct.c_void_p(torch.cuda.current_stream(self.device).cuda_stream)
        block = 128
        cuda_check(self.driver.cuLaunchKernel(self.kernel, (n + block - 1) // block,
                                             1, 1, block, 1, 1, 0, stream, argv, None),
                   "cuLaunchKernel")

    def integrate(self, kp, sigma, n, horizons, dt, *, strides=(1,), face_start=None):
        levels = len(sigma)
        logits = np.empty((len(strides), len(horizons), levels, n, 4))
        face_paths = np.empty((levels, n)) if face_start is not None else None
        snapshots = {round(t / dt): i for i, t in enumerate(horizons)}
        start_face_step = round(face_start / dt) if face_start is not None else None
        endpoints = sorted(set(snapshots) | ({start_face_step} if face_paths is not None else set()))
        assert all(endpoint % max(strides) == 0 for endpoint in endpoints)
        groups_per_batch = BATCH_SIZE // n
        maximum_logit = 0.0
        for start in range(0, levels, groups_per_batch):
            stop = min(levels, start + groups_per_batch)
            n_batch = (stop - start) * n
            gains = self.tensor(np.repeat(kp[start:stop], n))
            sigmas = self.tensor(np.repeat(sigma[start:stop], n))
            states = [self.initial.repeat(n_batch, 1) for _ in strides]
            peaks = [v.abs().amax(dim=1) for v in states]
            face = self.initial.new_zeros(n_batch)
            dw = self.initial.new_empty((NOISE_BLOCK_STEPS, n_batch, 4))
            offset = 0
            for endpoint in endpoints:
                while offset < endpoint:
                    batch = dw[:min(NOISE_BLOCK_STEPS, endpoint - offset)]
                    batch.normal_().mul_(math.sqrt(dt))
                    measure = start_face_step is not None and offset >= start_face_step
                    for v, peak, stride in zip(states, peaks, strides):
                        self.step(v, gains, sigmas, batch, peak, face, stride, dt, measure)
                    offset += len(batch)
                if endpoint in snapshots:
                    for i, v in enumerate(states):
                        logits[i, snapshots[endpoint], start:stop] = v.cpu().numpy().reshape(-1, n, 4)
            maximum_logit = max(maximum_logit, *(peak.max().item() for peak in peaks))
            if face_paths is not None:
                face_paths[start:stop] = face.cpu().numpy().reshape(-1, n) / (horizons[-1] - face_start)
        # A nonfinite logit cannot become finite after a logit-space increment.
        assert np.isfinite(logits).all() and math.isfinite(maximum_logit)
        if face_paths is not None:
            assert np.isfinite(face_paths).all()
        return logits, face_paths, maximum_logit


def ref_logits(v, kp, sigma):
    """Independent parameterized PyTorch expression for the solver smoke check."""
    p = BENCHMARK
    w, x, y, z = torch.sigmoid(v).unbind(dim=-1)
    qx, qz = torch.sigmoid(-v[..., [1, 3]]).unbind(dim=-1)
    fp = 16 + kp*(0.8 - x)
    a = torch.stack((
        -p["C_g"] - z*p["S_a"] + qz*p["F_a"] + qx*(fp + p["L_g"] - y*p["S_y"]),
        -p["C_p"] + w*fp + z*p["M_p"] + y*z*p["D_p"] + qz*p["B"],
        -p["C_y"] + qx*(z*p["D_p"] + w*p["S_y"]),
        -p["C_a"] + w*(p["S_a"] + p["F_a"]) + qx*(y*p["L_a"] - p["B"]),
    ), dim=-1)
    return a + sigma[..., None].square()*(torch.sigmoid(v) - 0.5)


def smoke_check(gpu):
    kp = gpu.tensor([5., 20., 30.])
    sig = gpu.tensor([0., 0.95, 1.5])
    extreme = gpu.tensor([[0., -650., -50., 690.], [2., 35., -4., 29.]])
    v0 = torch.cat((gpu.initial[None], extreme))
    dt = 0.001
    noise = torch.randn_like(v0.repeat(8, 1, 1)) * math.sqrt(dt)
    errors = {}
    for stride in (1, 2, 4):
        stepped = v0.clone()
        face = gpu.tensor([0., 0., 0.])
        peak = v0.abs().amax(dim=1)
        gpu.step(stepped, kp, sig, noise, peak, face, stride, dt, True)
        reference = v0.clone()
        reference_face = torch.zeros_like(face)
        for start in range(0, len(noise), stride):
            before = 5 - 12*torch.sigmoid(reference[:, 0]) + 3*torch.sigmoid(-reference[:, 1])
            reference += (dt*stride*ref_logits(reference, kp, sig)
                          + sig[:, None]*noise[start:start+stride].sum(dim=0))
            after = 5 - 12*torch.sigmoid(reference[:, 0]) + 3*torch.sigmoid(-reference[:, 1])
            reference_face += 0.5*dt*stride*(before + after - sig.square())
        state_error = (stepped - reference).abs().max().item()
        face_error = (face - reference_face).abs().max().item()
        assert state_error < 3e-12 and face_error < 1e-13
        errors[str(stride)] = {"max_logit_error": state_error, "face_integral_error": face_error}
    deficit_at_690 = torch.sigmoid(-v0[1, 3]).item()
    assert 2e-300 < deficit_at_690 < 3e-300 and torch.sigmoid(v0[1, 3]).item() == 1

    def continuous_rhs(_t, v):
        w, x, y, z = expit(v)
        qx, qz = expit(-v[[1, 3]])
        fp = 16 + 20*(0.8-x)
        return [-4 - 2*z + 10*qz + qx*(fp + 14 - 2*y),
                -12 + w*fp + 4*z + 8*y*z + 3*qz,
                -3 + qx*(8*z + 2*w), -5 + 12*w + qx*(6*y - 3)]

    ode = solve_ivp(continuous_rhs, (0., 20.), logit(U0), t_eval=[20.],
                    method="DOP853", rtol=1e-12, atol=1e-13)
    assert ode.success
    return {"fused_vs_pytorch": errors, "sigmoid_negative_690": deficit_at_690,
            "continuous_zero_noise_terminal_logit": ode.y[:, -1].tolist()}


def read_baseline():
    doc = json.loads(BASELINE.read_text(encoding="utf-8"))
    theory = json.loads(THEORY.read_text(encoding="utf-8"))
    assert theory["all_passed"]
    assert doc["meta"]["benchmark_parameters"] == BENCHMARK
    assert np.array_equal(doc["meta"]["initial_state"], U0)
    assert doc["meta"]["state_order"] == ["w", "x", "y", "z"]
    assert doc["meta"]["sde_clamp"] == [1e-5, 0.99999]
    a, b = doc["exp3_noise_transition"], doc["exp4_phase_diagrams"]["map_a"]
    assert (a["k_p"], a["dt"], a["horizon"], a["paths_per_sigma"]) == (20., 0.002, 20., 10_000)
    assert (b["dt"], b["horizon"], b["paths_per_cell"]) == (0.005, 15., 32)
    assert b["governance_success_event"] == "abs(x(T)-0.8) < 0.1 and z(T) > 0.9"
    return doc


def probability(success):
    n = len(success)
    k = int(np.count_nonzero(success))
    return {"successes": k, "n": n, "estimate": k/n, "cp95": cp_interval(k, n)}


def cp_interval(k, n, alpha=0.05):
    return [float(beta.ppf(alpha/2, k, n-k+1)) if k else 0.,
            float(beta.ppf(1-alpha/2, k+1, n-k)) if k < n else 1.]


def sample_mean(values, bounds=None):
    mean = float(np.mean(values))
    se = float(np.std(values, ddof=1) / math.sqrt(len(values)))
    lo, hi = mean - NORMAL_975*se, mean + NORMAL_975*se
    if bounds is not None:
        lo, hi = max(lo, bounds[0]), min(hi, bounds[1])
    return {"estimate": mean, "se": se, "normal_se95": [lo, hi]}


def terminal_fields(v):
    # Torch mirrored sigmoid preserves both small boundary distances. Outside
    # the safe direct-exp range the stable identity keeps the logit unchanged.
    t = torch.from_numpy(v)
    deficit = torch.sigmoid(-t[..., 3])
    extreme = t[..., 3] > 700
    if extreme.any():
        e = torch.exp(-t[..., 3][extreme])
        deficit[extreme] = e / (1 + e)
    assert torch.isfinite(deficit).all() and ((deficit >= 0) & (deficit <= 1)).all()
    return torch.sigmoid(t[..., 1]).numpy(), deficit.numpy()


def audit_success(v):
    return v[..., 3] > logit(0.9)


def safety_success(v):
    return (v[..., 1] > logit(0.7)) & (v[..., 1] < logit(0.9)) & audit_success(v)


def experiment_r1(gpu, data, baseline, checks):
    sigma = np.linspace(0., 1.5, 31)
    original = baseline["exp3_noise_transition"]["fine_sweep"]
    assert np.allclose(sigma, [row["sigma"] for row in original], rtol=0, atol=3e-16)
    n = 20_000
    v, face, maximum = gpu.integrate(np.full(31, 20.), sigma, n, (20.,), 0.002, face_start=10.)
    v = v[0, 0]
    x, q = terminal_fields(v)
    w = torch.sigmoid(torch.from_numpy(v[..., 0])).numpy()
    floor = (1 - baseline["meta"]["binary32_clamp"][1])**2
    rows = []
    for i, (s, old) in enumerate(zip(sigma, original)):
        z_moment = sample_mean(q[i]**2, (0., 1.))
        reliability = probability(audit_success(v[i]))
        frozen = -0.4 - 0.5*s*s
        transverse = sample_mean(face[i])
        x_sd = float(x[i].std(ddof=1))
        old_moment = old["mean_z_deficit_sq"]
        comparison_se = math.hypot(z_moment["se"], old["se_mean_z_deficit_sq"])
        delta = z_moment["estimate"] - old_moment
        top_count = n // 100
        top_sq = np.partition(q[i]**2, -top_count)[-top_count:]
        rows.append({
            "sigma": float(s),
            "z_deficit_sq": z_moment, "z_gt_0_9": reliability,
            "p_y_lt_0_1": float(np.mean(v[i, :, 2] < logit(0.1))),
            "x_mean": float(x[i].mean()), "x_sd": x_sd,
            "x_q025_q50_q975": np.quantile(x[i], [0.025, 0.5, 0.975]).tolist(),
            "w_mean": float(w[i].mean()), "w_sd": float(w[i].std(ddof=1)),
            "lambda_z_full": transverse,
            "lambda_z_frozen": float(frozen),
            "lambda_z_full_minus_frozen": float(transverse["estimate"] - frozen),
            "fraction_paths_below_original_deficit_floor": float(np.mean(q[i]**2 < floor)),
            "top_1pct_share_of_deficit_sq_sum": float(top_sq.sum() / (n*z_moment["estimate"])),
            "clamped_em_baseline": {
                "z_deficit_sq": old_moment, "z_deficit_sq_se": old["se_mean_z_deficit_sq"],
                "p_z_gt_0_9": old["p_z_gt_0_9"], "p_at_upper_clamp": old["p_z_at_upper_clamp"],
                "x_mean": old["means"][1], "x_sd": old["std"][1],
            },
            "logit_minus_clamped_em": {
                "z_deficit_sq": delta,
                "z_deficit_sq_approx_normal_95_independent_samples":
                    [delta - NORMAL_975*comparison_se, delta + NORMAL_975*comparison_se],
                "p_z_gt_0_9": reliability["estimate"] - old["p_z_gt_0_9"],
                "x_mean": float(x[i].mean() - old["means"][1]), "x_sd": x_sd - old["std"][1],
            },
        })
    zero_error = abs(v[0, 0] - checks["continuous_zero_noise_terminal_logit"])
    assert rows[0]["z_gt_0_9"]["successes"] == n and x[0].std() < 1e-14
    assert zero_error.max() < 0.02
    checks["zero_noise_logit_absolute_error_at_T20_dt_0_002"] = zero_error.tolist()
    data.update(r1_sigma=sigma, r1_terminal_logit=v, r1_transverse_path=face)
    return {"dt": 0.002, "T": 20., "k_p": 20., "n": n,
            "original_floor_squared_float32": float(floor),
            "max_abs_logit": maximum, "rows": rows}


def experiment_r2(gpu, data):
    sigma = np.array([0.5, 0.85, 0.95, 1.10, 1.30, 1.50])
    horizons = (10., 20., 40., 80.)
    n = 10_000
    v, _, maximum = gpu.integrate(np.full(len(sigma), 20.), sigma, n, horizons, 0.002)
    v = v[0]
    _, deficit = terminal_fields(v)
    rows = []
    for i, t in enumerate(horizons):
        for j, s in enumerate(sigma):
            q = deficit[i, j]
            qs = np.quantile(q, [0.99, 0.999])
            assert 0 <= qs[0] <= qs[1] <= 1
            rows.append({"T": t, "sigma": float(s),
                         "z_deficit_sq": sample_mean(q**2, (0., 1.)),
                         "z_gt_0_9": probability(audit_success(v[i, j])),
                         "z_deficit_q99_q999": qs.tolist(),
                         "gbm_second_moment": 0.25**2 * math.exp((-0.8+s*s)*t)})
    data.update(r2_sigma=sigma, r2_horizons=np.array(horizons), r2_terminal_logit=v)
    return {"dt": 0.002, "k_p": 20., "n": n, "max_abs_logit": maximum, "rows": rows}


def downcrossings(grid, p):
    pairs = np.flatnonzero((p[:-1] >= SAFETY_TARGET) & (p[1:] < SAFETY_TARGET))
    return [float(grid[i] + (grid[i+1]-grid[i])*(p[i]-SAFETY_TARGET)/(p[i]-p[i+1]))
            for i in pairs]


def baseline_ceilings(kp_grid, baseline):
    with np.load(BASELINE_ARRAYS) as original:
        kp = original["exp4a_kp"]
        sigma = original["exp4a_sigma"]
        p = original["exp4a_governance_success"]
    assert tuple(p.shape) == tuple(baseline["exp4_phase_diagrams"]["map_a"]["grid_shape"])
    assert np.array_equal(p*32, np.rint(p*32))
    rows = []
    for k in kp_grid:
        j = np.argmin(abs(kp-k))
        crossings = downcrossings(sigma, p[:, j])
        assert crossings and p[0, j] >= SAFETY_TARGET
        rows.append({"k_p": float(kp[j]), "n": 32, "first_crossing": crossings[0],
                     "all_downcrossings": crossings})
    return rows


def safety_window(grid, counts, n):
    ci = np.array([cp_interval(int(k), n) for k in counts])
    p = counts/n
    curves = (ci[:, 0], p, ci[:, 1])
    crossings = [downcrossings(grid, curve) for curve in curves]
    assert all(crossings) and ci[0, 0] >= SAFETY_TARGET and ci[-1, 1] < SAFETY_TARGET
    lo, point, hi = (curve[0] for curve in crossings)
    assert lo <= point <= hi
    # Exact binomial pointwise intervals do not give exact coverage after
    # interpolation. Invert simultaneous intervals on the fixed main grid
    # for a conservative discrete bracket, conditional on a single crossing.
    simultaneous = np.array([cp_interval(int(k), n, alpha=0.05/len(grid)) for k in counts])
    guaranteed_above = grid[simultaneous[:, 0] >= SAFETY_TARGET]
    guaranteed_below = grid[simultaneous[:, 1] < SAFETY_TARGET]
    exact_bracket = None
    if len(guaranteed_above) and len(guaranteed_below):
        lower, upper = float(guaranteed_above[-1]), float(guaranteed_below[0])
        if lower <= upper:
            exact_bracket = [lower, upper]
    return {"sigma_max_90": point, "interpolated_pointwise_cp95": [lo, hi],
            "simultaneous_95_grid_bracket_given_single_crossing": exact_bracket,
            "all_downcrossings_lower_estimate_upper": crossings,
            "grid": [{"sigma": float(s), "successes": int(k), "estimate": float(phat),
                      "cp95": interval.tolist(), "simultaneous_cp95": band.tolist()}
                     for s, k, phat, interval, band in zip(grid, counts, p, ci, simultaneous)]}


def experiment_r3(gpu, data, baseline):
    kp = np.array([5., 10., 15., 20., 25., 30.])
    pilot_sigma = np.linspace(0., 1.5, 31)
    pilot_n, n, band_n = 1024, 4096, 10_000
    pilot, _, peak_pilot = gpu.integrate(np.repeat(kp, len(pilot_sigma)),
                                        np.tile(pilot_sigma, len(kp)), pilot_n, (15.,), 0.005)
    pilot_counts = safety_success(pilot[0, 0]).sum(axis=-1).reshape(len(kp), -1)
    centers = [downcrossings(pilot_sigma, p/pilot_n)[0] for p in pilot_counts]
    grid = np.array([np.linspace(max(0., s-0.12), s+0.12, 41) for s in centers])
    print("  R3 pilot crossings:", " ".join(f"{s:.4f}" for s in centers), flush=True)
    main, _, peak_main = gpu.integrate(np.repeat(kp, grid.shape[1]), grid.ravel(), n, (15.,), 0.005)
    main = main[0, 0].reshape(len(kp), grid.shape[1], n, 4)
    counts = safety_success(main).sum(axis=-1)
    original = baseline_ceilings(kp, baseline)
    rows = [dict(k_p=float(k), clamped_em_coarse=old, **safety_window(g, c, n))
            for k, old, g, c in zip(kp, original, grid, counts)]

    band_kp = np.repeat(kp[-3:], 3)
    band_sigma = np.tile([0.85, 0.90, 0.95], 3)
    band, _, peak_band = gpu.integrate(band_kp, band_sigma, band_n, (15.,), 0.005)
    band = band[0, 0]
    critical = []
    for k, s, v in zip(band_kp, band_sigma, band):
        both, auditor = probability(safety_success(v)), probability(audit_success(v))
        assert both["successes"] <= auditor["successes"]
        critical.append({"k_p": float(k), "sigma": float(s), "composite_success": both,
                         "z_gt_0_9": auditor})
    data.update(r3_kp=kp, r3_sigma=grid, r3_terminal_logit=main, r3_pilot_sigma=pilot_sigma,
                r3_pilot_counts=pilot_counts, r3_band_kp=band_kp, r3_band_sigma=band_sigma,
                r3_band_terminal_logit=band)
    return {"dt": 0.005, "T": 15., "n": n, "pilot_n": pilot_n, "band_n": band_n,
            "max_abs_logit": max(peak_pilot, peak_main, peak_band),
            "ceiling_rule": "First descending crossing, linear interpolation of each raw curve.",
            "coverage": "Exact pointwise binomial CP95; interpolated ceiling bounds are approximate. "
                        "Bonferroni CP grid brackets control 95% coverage per gain given a single "
                        "downward crossing, conditional on the independent pilot's grid.",
            "rows": rows, "critical_band": critical}


def timestep_stats(v):
    x, q = terminal_fields(v)
    hit = audit_success(v).astype(np.float64)
    x_mean, x_sd = x.mean(), x.std(ddof=1)
    x_sd_influence = ((x-x_mean)**2 - np.mean((x-x_mean)**2)) / (2*x_sd)
    metrics = dict(x_mean=float(x_mean), x_sd=float(x_sd),
                   p_z_gt_0_9=float(hit.mean()), z_deficit_sq=float(np.mean(q**2)))
    contributions = dict(x_mean=x, x_sd=x_sd_influence, p_z_gt_0_9=hit, z_deficit_sq=q**2)
    return metrics, contributions


def experiment_r4(gpu, data):
    sigma = np.array([0.5, 0.95, 1.30])
    strides = (4, 2, 1)
    dt = 0.001
    n = 10_000
    v, _, maximum = gpu.integrate(np.full(len(sigma), 20.), sigma, n, (20.,), dt, strides=strides)
    v = v[:, 0]
    rows = []
    for j, s in enumerate(sigma):
        fine, fine_contributions = timestep_stats(v[-1, j])
        for i, stride in enumerate(strides):
            values, contributions = timestep_stats(v[i, j])
            matched = {}
            for metric, value in values.items():
                delta = value - fine[metric]
                se = float((contributions[metric] - fine_contributions[metric]).std(ddof=1)/math.sqrt(n))
                matched[metric] = {"signed": delta, "absolute": abs(delta), "paired_se": se,
                                   "paired_normal_95": [delta-NORMAL_975*se, delta+NORMAL_975*se]}
            path_rmse = float(np.sqrt(np.mean((v[i, j] - v[-1, j])**2)))
            rows.append({"sigma": float(s), "dt": dt*stride, **values,
                         "difference_vs_fine": matched, "paired_logit_rmse_vs_fine": path_rmse})
        assert rows[-3]["paired_logit_rmse_vs_fine"] > rows[-2]["paired_logit_rmse_vs_fine"] > 0
        assert rows[-1]["paired_logit_rmse_vs_fine"] == 0
    data.update(r4_sigma=sigma, r4_dt=dt*np.array(strides), r4_terminal_logit=v)
    return {"T": 20., "k_p": 20., "n": n, "max_abs_logit": maximum, "rows": rows,
            "coupling": "Identical float64 fine increments; adjacent sums of two or four.",
            "sd_se": "Paired first-order influence approximation for the difference in sample SDs."}


def main():
    wall_start = perf_counter()
    assert torch.cuda.is_available(), "This run requires CUDA."
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    original = read_baseline()
    gpu = LogitCUDA()
    checks = smoke_check(gpu)
    torch.manual_seed(SEED)
    data, metrics, timings = {}, {}, {}
    steps = (("R1", experiment_r1, (original, checks)), ("R2", experiment_r2, ()),
             ("R3", experiment_r3, (original,)), ("R4", experiment_r4, ()))
    for name, experiment, extra in steps:
        print(f"{name} started", flush=True)
        torch.cuda.reset_peak_memory_stats()
        started, finished = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        wall = perf_counter()
        started.record()
        metrics[name] = experiment(gpu, data, *extra)
        finished.record()
        finished.synchronize()
        timings[name] = {"wall_seconds": perf_counter() - wall,
                         "cuda_stream_elapsed_seconds": started.elapsed_time(finished)/1000,
                         "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(),
                         "peak_cuda_reserved_bytes": torch.cuda.max_memory_reserved()}
        assert timings[name]["peak_cuda_reserved_bytes"] < VRAM_LIMIT
        print(f"{name} finished: {json.dumps(timings[name])}", flush=True)
    assert all(np.isfinite(values).all() for values in data.values())
    expected = {"r1_terminal_logit": (31, 20_000, 4), "r1_transverse_path": (31, 20_000),
                "r2_terminal_logit": (4, 6, 10_000, 4), "r3_terminal_logit": (6, 41, 4096, 4),
                "r3_band_terminal_logit": (9, 10_000, 4), "r4_terminal_logit": (3, 3, 10_000, 4)}
    assert all(data[key].shape == shape for key, shape in expected.items())
    artifact = HERE / "sde_rigor_data.npz"
    np.savez_compressed(artifact, **data)
    metadata = {
        "seed": SEED, "gpu": torch.cuda.get_device_name(), "torch": torch.__version__,
        "cuda": torch.version.cuda, "dtype": "float64", "batch_size_limit": BATCH_SIZE,
        "benchmark_parameters": BENCHMARK, "initial_state": U0.tolist(),
        "state_order": ["w", "x", "y", "z"],
        "solver": "Euler–Maruyama on the exact additive-noise Itô logit transform, no state clamp.",
        "noise": "Independent standard Brownian coordinates across paths and players.",
        "complement": "Direct sigmoid of negative logit, using exp(-abs(v)) in the fused step.",
        "r1_exponent": "Finite-time transverse boundary coefficient sampled along full-SDE paths; "
                       "trapezoidal integration on [10,20] with y=0 in the transverse formula.",
        "r1_moment_ci": "Pointwise normal SE interval clipped to [0,1]; coverage is approximate.",
        "max_abs_logit_observed": max(r["max_abs_logit"] for r in metrics.values()),
        "wall_seconds_through_npz": perf_counter() - wall_start,
        "experiment_runtime": timings, "validation": checks,
        "sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                   for p in (BASELINE, BASELINE_ARRAYS, THEORY, artifact)},
        "array_manifest": {k: {"shape": list(a.shape), "dtype": str(a.dtype)} for k, a in data.items()},
    }
    result = json.dumps({"meta": metadata, **metrics}, indent=2, allow_nan=False)
    (HERE / "sde_rigor_metrics.json").write_text(result + "\n", encoding="utf-8")
    print(f"All validations passed. Max |logit|: {metadata['max_abs_logit_observed']:.9f}. "
          f"Wall time: {perf_counter()-wall_start:.3f} s.", flush=True)


if __name__ == "__main__":
    main()
