import os
#!/usr/bin/env python3
"""Delay stability, nonlinear Hopf direction, and CUDA trajectory sweeps."""

import ctypes as ct
import importlib.util
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
from scipy.optimize import root
import sympy as sp
import torch


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DT = .002
HORIZON = 40.
WINDOW = 10.
BATCH = 8192
SYS_GAIN = 20.
CRITICAL_COST = 172 / 15
AUDIT = Path(os.environ["FIGURE_AUDIT_DIR"]) if "FIGURE_AUDIT_DIR" in os.environ else Path("__disabled_audit__")
sys.dont_write_bytecode = True


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


BASE = load("baseline_simulator", ROOT / "src/02_sim_gpu_torch.py")

CUDA = r"""
__device__ State<double> delay_drift(State<double> u, Parameters<double> p, double xd) {
    const double w=u.w, x=u.x, y=u.y, z=u.z;
    const double fine=16+p.kp*(0.8-xd);
    auto m=mobility(u);
    return {
        m.w*(-p.Cg-z*p.Sa+(1-z)*p.Fa+(1-x)*(fine+p.Lg-y*p.Sy)),
        m.x*(-p.Cp+w*fine+z*p.Mp+y*z*p.Dp+(1-z)*p.B),
        m.y*(-p.Cy+(1-x)*(z*p.Dp+w*p.Sy)),
        m.z*(-p.Ca+w*(p.Sa+p.Fa)-(1-x)*p.B+y*(1-x)*p.La)
    };
}

extern "C" __global__ void delay_steps(
    State<double>* states, const Parameters<double>* params, const int* lag,
    double2* ring, int slots, State<double>* trace, double4* extrema,
    int n, double h, int offset, int steps, int previous_start, int late_start
) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=n) return;
    auto u=states[i];
    const auto p=params[i];
    const int d=lag[i];
    auto ranges=extrema[i];
    if (offset==0) {
        for (int slot=0; slot<slots; ++slot) ring[slot*n+i]=make_double2(u.x,0.);
        ring[i].y=delay_drift(u,p,u.x).x;
    }
    for (int s=offset; s<offset+steps; ++s) {
        if (d==0) {
            u=rk4(u,p,h);
        } else {
            const int j=(s-d+slots)%slots;
            const auto left=ring[j*n+i];
            const auto right=ring[((j+1)%slots)*n+i];
            // The prescribed constant history has zero left derivative at t=0.
            const double right_slope=(s-d+1==0) ? 0. : right.y;
            const double middle=(left.x+right.x)*0.5+h*(left.y-right_slope)*0.125;
            const auto a=delay_drift(u,p,left.x);
            const auto b=delay_drift(stage(u,a,h/2),p,middle);
            const auto c=delay_drift(stage(u,b,h/2),p,middle);
            const auto e=delay_drift(stage(u,c,h),p,right.x);
            u={
                u.w+rk4_increment(a.w,b.w,c.w,e.w,h),
                u.x+rk4_increment(a.x,b.x,c.x,e.x,h),
                u.y+rk4_increment(a.y,b.y,c.y,e.y,h),
                u.z+rk4_increment(a.z,b.z,c.z,e.z,h)
            };
            ring[((s+1)%slots)*n+i]=make_double2(u.x,delay_drift(u,p,right.x).x);
        }
        if (trace) trace[(s+1)*n+i]=u;
        if (s+1>=late_start) {
            ranges.z=fmin(ranges.z,u.x);
            ranges.w=fmax(ranges.w,u.x);
        }
        if (s+1>=previous_start && s+1<=late_start) {
            ranges.x=fmin(ranges.x,u.x);
            ranges.y=fmax(ranges.y,u.x);
        }
    }
    states[i]=u;
    extrema[i]=ranges;
}
"""


def stepper():
    source = BASE.KERNELS
    try:
        BASE.KERNELS += CUDA
        gpu = BASE.CudaStepper()
    finally:
        BASE.KERNELS = source
    return gpu, gpu.function(b"delay_steps")


def simulate(gpu, kernel, gain, delay, initial, cost=12., horizon=HORIZON, trace=False):
    gain, delay, cost = map(np.ravel, np.broadcast_arrays(gain, delay, cost))
    lags = np.rint(delay / DT).astype(np.int32)
    steps = round(horizon / DT)
    initials = np.broadcast_to(initial, (len(gain), 4))
    timings, terminals, extrema, histories = [], [], [], []
    for start in range(0, len(gain), BATCH):
        part = slice(start, start + BATCH)
        n = len(lags[part])
        slots = int(lags[part].max()) + 2
        tensor = lambda values: torch.tensor(values, device=gpu.device)
        states = tensor(initials[part])
        params = tensor(BASE.parameter_rows(n, k_p=gain[part], C_p=cost[part]))
        lag = tensor(lags[part])
        ring = torch.empty((slots, n, 2), dtype=torch.float64, device=gpu.device)
        limits = tensor(np.tile([1., 0., 1., 0.], (n, 1)))
        path = torch.empty((steps+1, n, 4), dtype=torch.float64, device=gpu.device) if trace else None
        if trace:
            path[0] = states
        first, last = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        first.record()
        for offset in range(0, steps, 250):
            gpu.launch(
                kernel, n, BASE.pointer(states), BASE.pointer(params), BASE.pointer(lag),
                BASE.pointer(ring), ct.c_int(slots), BASE.pointer(path), BASE.pointer(limits),
                ct.c_int(n), ct.c_double(DT), ct.c_int(offset),
                ct.c_int(min(250, steps-offset)),
                ct.c_int(steps-round(2*WINDOW/DT)), ct.c_int(steps-round(WINDOW/DT)),
            )
        last.record()
        last.synchronize()
        timings.append(first.elapsed_time(last) / 1000)
        terminals.append(states.cpu().numpy())
        extrema.append(limits.cpu().numpy())
        if trace:
            histories.append(path.cpu().numpy())
    terminal, bounds = np.concatenate(terminals), np.concatenate(extrema)
    assert np.isfinite(terminal).all() and np.isfinite(bounds).all()
    assert np.all((terminal >= -1e-12) & (terminal <= 1+1e-12))
    if trace:
        paths = np.concatenate(histories, axis=1)
        assert np.isfinite(paths).all() and np.all((paths >= -1e-12) & (paths <= 1+1e-12))
        return terminal, bounds, sum(timings), paths
    return terminal, bounds, sum(timings)


def coefficients(cost):
    w = (np.asarray(cost) - 4) / 16
    mobility = w*(1-w)
    return 76.8*mobility, .16*w, .512*mobility


def hopf(gain, cost=12.):
    c, a, b = coefficients(cost)
    gain = np.asarray(gain)
    ak, bk = a*gain, b*gain
    disc = np.sqrt(ak**4 + 4*c*ak**2 + 4*bk**2)
    delta = (ak**2 + disc)/2
    frequency = np.sqrt(c+delta)
    delay = np.arctan(a*frequency/b)/frequency
    speed = 1.0 / (2/delta + ak/((bk+1j*ak*frequency)*1j*frequency)
                   - delay/(1j*frequency))
    omega_gain = delta**2/(gain*frequency*disc)
    t_gain = (a*b/(b*b+a*a*frequency**2) - delay)*omega_gain/frequency
    return frequency, delay, speed.real, t_gain


def qpoly(lam, gain, delay, cost=12.):
    c, a, b = coefficients(cost)
    return lam**2+c+gain*(a*lam+b)*np.exp(-lam*delay)


def nearby_root(gain, delay, frequency, cost=12.):
    def residual(v):
        value = qpoly(complex(*v), gain, delay, cost)
        return [value.real, value.imag]

    solved = root(residual, [0., frequency], tol=1e-11)
    assert np.linalg.norm(residual(solved.x)) < 1e-9
    return complex(*solved.x)


def verify_analytic():
    R = sp.Rational
    w, x, y, z, xd, k, cp = sp.symbols("w x y z x_d k_p C_p")
    lam, lag_factor = sp.symbols("lambda exp_minus_lambda_tau")
    fine = 16+k*(R(4,5)-xd)
    f = sp.Matrix([
        w*(1-w)*(-4-2*z+10*(1-z)+(1-x)*(fine+14-2*y)),
        x*(1-x)*(-cp+w*fine+4*z+8*y*z+3*(1-z)),
        y*(1-y)*(-3+(1-x)*(8*z+2*w)),
        z*(1-z)*(-5+12*w-3*(1-x)+6*y*(1-x)),
    ])
    eq = dict(zip((w,x,y,z,xd), ((cp-4)/16, R(4,5), 0, 1, R(4,5))))
    checks = {}

    def check(name, result):
        assert result, name
        checks[name] = True

    check("equilibrium_for_all_gains_and_delays", f.subs(eq).applyfunc(sp.simplify) == sp.zeros(4,1))
    current = f.jacobian([w,x,y,z]).subs(eq)
    delayed = sp.zeros(4,4)
    delayed[:,1] = f.diff(xd).subs(eq)
    check("transverse_eigenvalues", (
        current[2,2].subs(cp,12) == -R(6,5)
        and current[3,3].subs(cp,12) == -R(2,5)
        and sp.expand(current[3,3]+(15*cp-172)/20) == 0
        and sp.expand(current[2,2]-(cp-60)/40) == 0
        and current[2:4,:2] == delayed[2:4,:2] == sp.zeros(2)
        and current[2,3] == current[3,2] == 0
        and delayed[2:4,2:4] == sp.zeros(2)
    ))
    A = current[:2,:2].applyfunc(sp.factor)
    B = delayed[:2,:2].applyfunc(sp.factor)
    characteristic = sp.factor((lam*sp.eye(2)-A-B*lag_factor).det())
    wp = eq[w]
    c = R(384,5)*wp*(1-wp)
    a = R(4,25)*wp
    b = R(64,125)*wp*(1-wp)
    check("generalized_quasipolynomial", sp.expand(characteristic-lam**2-c-k*(a*lam+b)*lag_factor) == 0)
    check("benchmark_quasipolynomial", sp.expand(
        characteristic.subs(cp,12)-lam**2-R(96,5)-k*lag_factor*(R(2,25)*lam+R(16,125))) == 0)
    # Reduce the imaginary-root modulus condition to a quadratic in delta=omega²-c.
    aa, bb, cc, kk, d, omega = sp.symbols("a b c k delta omega", positive=True)
    modulus = d**2-(aa*kk)**2*d-kk**2*(aa**2*cc+bb**2)
    discriminant = (aa*kk)**4+4*kk**2*(aa**2*cc+bb**2)
    above = ((aa*kk)**2+sp.sqrt(discriminant))/2
    check("closed_form_high_frequency", sp.simplify(modulus.subs(d,above)) == 0)
    check("positive_crossing_denominator", sp.simplify(sp.diff(modulus,d).subs(d,above)-sp.sqrt(discriminant)) == 0)
    # Re(1/(d lambda/d tau)) at the high root is 2/delta - a²/(b²+a² omega²).
    inv_speed = 2/d-aa**2/(bb**2+aa**2*omega**2)
    check("crossing_real_part_identity", sp.simplify(
        (inv_speed-(2*d-(aa*kk)**2)/d**2).subs(omega**2,(d**2/kk**2-bb**2)/aa**2)) == 0)
    gain_derivative = -sp.diff(modulus,kk)/sp.diff(modulus,d)
    check("frequency_gain_derivative_identity", sp.simplify(
        (gain_derivative-2*d**2/(kk*sp.diff(modulus,d))).subs(bb**2,d**2/kk**2-aa**2*(cc+d))) == 0)
    r = sp.symbols("r", positive=True)
    check("decreasing_delay_phase_identity", sp.simplify(
        sp.diff(sp.atan(r)-r/(1+r*r),r)-2*r*r/(1+r*r)**2) == 0)
    check("low_frequency_crosses_later", sp.simplify((c-40*b)/(wp*(1-wp))) == R(1408,25))

    gain = np.linspace(2,40,401)
    costs = np.linspace(11.5,14.4,47)[:,None]
    freq, tau, crossing, slope = hopf(gain, costs)
    check("grid_residual_and_monotonicity", (
        np.max(abs(qpoly(1j*freq,gain,tau,costs))) < 1e-11
        and np.min(crossing) > 0 and np.max(slope) < 0
    ))
    samples = np.array([5,10,20,30,40])
    f0,t0,v0,g0 = hopf(samples)
    check("quoted_delays_rounded_to_four_places",
          np.array_equal(t0.round(4), [.2688,.2593,.2412,.2244,.2090]))
    eps = 1e-5
    errors = []
    for gain_i, freq_i, tau_i, v_i in zip(samples,f0,t0,v0):
        left = nearby_root(gain_i,tau_i-eps,freq_i)
        right = nearby_root(gain_i,tau_i+eps,freq_i)
        assert left.real < 0 < right.real
        errors.append(abs((right.real-left.real)/(2*eps)-v_i))
    check("scipy_root_crossing", max(errors) < 1e-6)
    nonlinear = hopf_direction(f, (w,x,xd), eq, cp, k, A, B)
    check("supercritical_benchmark_hopf", nonlinear["delay_shift_per_squared_x_harmonic"] > 0)
    return {
        "assertions": checks, "benchmark_characteristic": str(characteristic.subs(cp,12).expand()),
        "generalized_coefficients_c_a_b": [str(value) for value in (c,a,b)],
        "high_frequency_formula": "delta = ((a*k)^2 + sqrt((a*k)^4 + 4*k^2*(a^2*c+b^2)))/2; omega=sqrt(c+delta); tau=atan(a*omega/b)/omega",
        "first_crossing_proof": "At tau=0 the wx quadratic is Hurwitz. Both modulus roots are real and give positive squared frequencies on the domain. The low-frequency branch has first phase pi+atan(a*omega/b), and the high-frequency branch has phase atan(a*omega/b), so the high branch crosses first. D(0)>0.",
        "crossing_proof": "Re(1/lambda_tau) = sqrt(discriminant)/delta^2 > 0. The high frequency increases with gain. atan(r)-r/(1+r^2) increases from zero, so atan(a*omega/b)/omega decreases with omega.",
        "benchmark_transverse_eigenvalues": [-1.2,-.4],
        "generalized_transverse_eigenvalues": ["(Cp-60)/40","(172-15*Cp)/20"],
        "minimum_crossing_speed_on_grid": float(crossing.min()),
        "maximum_delay_gain_slope_on_grid": float(slope.max()),
        "max_scipy_crossing_speed_error": max(errors),
        "max_characteristic_residual": float(np.max(abs(qpoly(1j*freq,gain,tau,costs)))),
        "benchmark_gain_samples": [
            dict(k_p=int(i), omega=float(j), tau=float(l), crossing_speed=float(m), d_tau_d_gain=float(n))
            for i,j,l,m,n in zip(samples,f0,t0,v0,g0)
        ],
        "nonlinear_hopf": nonlinear,
    }


def hopf_direction(f, variables, eq, cp, k, A, B):
    """Third-order Fourier solvability on y=0, z=1, normalized by x's first harmonic."""
    at = {cp: 12, k: SYS_GAIN}
    origin = {var: value.subs(at) if isinstance(value,sp.Basic) else value
              for var,value in eq.items()}
    origin.update(at)
    H = np.array([[[float(f[m].diff(i,j).subs(origin)) for j in variables]
                   for i in variables] for m in range(2)])
    C = np.array([[[[float(f[m].diff(i,j,l).subs(origin)) for l in variables]
                     for j in variables] for i in variables] for m in range(2)])
    A, B = (np.array(matrix.subs(at), dtype=float) for matrix in (A,B))
    omega, tau, speed, _ = hopf(SYS_GAIN)
    phase = np.exp(-1j*omega*tau)

    def M(n):
        return 1j*n*omega*np.eye(2)-A-B*phase**n

    def augment(v,n):
        return np.r_[v,phase**n*v[1]]

    M1 = M(1)
    q = np.array([-M1[0,1]/M1[0,0], 1.])
    assert np.linalg.norm(M1@q) < 1e-11
    u = augment(q,1)
    h = lambda p,q: np.einsum("ijk,j,k->i",H,p,q)
    c0 = np.linalg.solve(M(0),h(u,u.conj()))
    c2 = np.linalg.solve(M(2),h(u,u)/2)
    forcing = (h(u,augment(c0,0))+h(u.conj(),augment(c2,2))
               + np.einsum("ijkl,j,k,l->i",C,u,u,u.conj())/2)
    left = np.array([M1[1,0],-M1[0,0]])
    column_tau = left@(1j*omega*B*phase)@q
    column_omega = left@(1j*np.eye(2)+1j*tau*B*phase)@q
    matrix = np.array([[column_tau.real,column_omega.real],[column_tau.imag,column_omega.imag]])
    rhs = left@forcing
    tau2, omega2 = np.linalg.solve(matrix,[rhs.real,rhs.imag])
    return {
        "method": "Third-order Fourier solvability on the invariant wx face: solve harmonics 0 and 2 at O(r²), then project harmonic 1 at O(r³). r is the magnitude of the first x Fourier coefficient.",
        "delay_shift_per_squared_x_harmonic": float(tau2),
        "frequency_shift_per_squared_x_harmonic": float(omega2),
        "cubic_radial_coefficient_in_x_harmonic_normalization": float(-speed*tau2),
        "interpretation": "Positive delay shift and crossing speed give a locally attracting periodic branch at k_p=20.",
    }


def cpu_reference(delay, horizon=HORIZON, dt=.0005):
    """Independent scalar RK4 with full history and cubic Lagrange interpolation."""
    w0, x0, y0, z0 = BASE.U0
    steps = round(horizon/dt)
    whole, fraction = divmod(delay/dt, 1)
    whole = int(whole)
    out = np.empty((steps + 1, 4))
    out[0] = w0,x0,y0,z0

    def past_x(index, stage_fraction):
        index -= whole
        offset = stage_fraction - fraction
        if offset < 0:
            index -= 1
            offset += 1
        if index < 0:
            return x0
        if offset == 0:
            return out[index,1]
        # Use four endpoint values, with a one-sided stencil next to the
        # initial-history derivative discontinuity.
        start = max(0,index-1)
        r = index-start+offset
        a,b,c,d = out[start:start+4,1]
        return (-(r-1)*(r-2)*(r-3)*a/6 + r*(r-2)*(r-3)*b/2
                - r*(r-1)*(r-3)*c/2 + r*(r-1)*(r-2)*d/6)

    def f(state, xd):
        w,x,y,z = state
        fine = 16 + 20*(.8-xd)
        return np.array([
            w*(1-w)*(-4 - 2*z + 10*(1-z) + (1-x)*(fine+14-2*y)),
            x*(1-x)*(-12+w*fine+4*z+8*y*z+3*(1-z)),
            y*(1-y)*(-3+(1-x)*(8*z+2*w)),
            z*(1-z)*(-5+12*w-3*(1-x)+6*y*(1-x)),
        ])

    for index in range(steps):
        u = out[index]
        left, mid, right = (past_x(index,c) for c in (0,.5,1))
        a = f(u,left)
        b = f(u+dt/2*a,mid)
        c = f(u+dt/2*b,mid)
        d = f(u+dt*c,right)
        out[index+1] = u+dt/6*(a+2*b+2*c+d)
    assert np.isfinite(out).all()
    return out


def validate_cpu(requested, traces, data):
    rows = []
    for index, delay in enumerate(requested):
        effective = float(np.rint(delay/DT)*DT)
        matched = cpu_reference(effective)
        nominal = matched if abs(effective-delay) < 1e-12 else cpu_reference(delay)
        device = traces[:,index]
        matched_sampled, nominal_sampled = matched[::4], nominal[::4]
        error = abs(device-matched_sampled)
        late = slice(round((HORIZON-WINDOW)/DT),None)
        amp = lambda arr: float(np.ptp(arr[late,1])/2)
        rows.append({
            "requested_tau": float(delay), "gpu_tau": effective,
            "max_state_error_matched_delay": error.max(axis=0).tolist(),
            "terminal_max_error_matched_delay": float(error[-1].max()),
            "max_state_error_nominal_delay": abs(device-nominal_sampled).max(axis=0).tolist(),
            "gpu_late_amplitude": amp(device), "cpu_matched_late_amplitude": amp(matched_sampled),
            "cpu_nominal_late_amplitude": amp(nominal_sampled),
        })
        assert error.max() < 2e-5, rows[-1]
        data[f"cpu_matched_{index}"], data[f"cpu_nominal_{index}"] = matched, nominal
    return rows


def map_summary(gain, delay, bounds):
    amplitude_early = (bounds[...,1]-bounds[...,0])/2
    amplitude_late = (bounds[...,3]-bounds[...,2])/2
    frequency, threshold, _, _ = hopf(gain)
    applied = np.rint(delay/DT)*DT
    gap = applied-threshold
    predicted = gap > 0
    summary = {
        "grid_shape": list(gap.shape), "horizon": HORIZON, "window": [30.,40.],
        "amplitude_definition": "Half the range of x on [30,40].",
        "max_amplitude": float(amplitude_late.max()),
        "max_below_curve_amplitude": float(amplitude_late[~predicted].max()),
        "max_above_curve_amplitude": float(amplitude_late[predicted].max()),
        "above_curve_cells_at_effective_delay": int(predicted.sum()),
        "max_delay_rounding_error": float(abs(delay-applied).max()),
    }
    for side, mask in (("below",gap < -.02),("above",gap > .02)):
        summary[f"{side}_curve_by_more_than_0_02"] = {
            "cells": int(mask.sum()),
            "amplitude_median": float(np.median(amplitude_late[mask])),
            "fraction_late_amplitude_above_0_01": float(np.mean(amplitude_late[mask] > .01)),
            "fraction_late_amplitude_grows_vs_20_30": float(np.mean(amplitude_late[mask] > amplitude_early[mask])),
        }
    for j in (0, len(frequency.ravel())//2, len(frequency.ravel())-1):
        i = np.unravel_index(j,frequency.shape)
        assert abs(qpoly(1j*frequency[i],gain[0,i[1]],threshold[i])) < 1e-10
    return summary,amplitude_late


def joint_check(gpu, kernel, data):
    base_cost = np.linspace(11.5,14.4,59)
    costs = np.r_[11.2,11.4,base_cost,12.0]
    costs = np.unique(costs)
    c, requested = np.meshgrid(costs,np.linspace(.15,.33,91))
    freq, threshold, _, _ = hopf(SYS_GAIN,c)
    effective = np.rint(requested/DT)*DT
    # Small interior perturbation so the test excites both wx and z modes.
    initial = np.stack([(c-4)/16+.0002,np.full_like(c,.7998),
                        np.zeros_like(c),np.full_like(c,.99999)],axis=-1)
    terminal, bounds, seconds = simulate(gpu,kernel,SYS_GAIN,requested,initial.reshape(-1,4),cost=c)
    terminal, bounds = terminal.reshape(*c.shape,4), bounds.reshape(*c.shape,4)
    rate_z = np.log(np.maximum(1-terminal[...,3],np.finfo(float).eps)/1e-5)/HORIZON
    short_terminal,_,short_seconds = simulate(
        gpu,kernel,SYS_GAIN,requested,initial.reshape(-1,4),cost=c,horizon=12.)
    short_z = short_terminal[:,3].reshape(c.shape)
    short_rate = np.log((1-short_z)/1e-5)/12
    expected_z = c > CRITICAL_COST
    short_agreement = (short_rate < 0) == expected_z
    assert short_agreement.all()
    # Check the wx spectral sign near the analytical curve at every sampled cost.
    root_real, numeric = [], []
    for cost in costs:
        omega, tau = hopf(SYS_GAIN,cost)[:2]
        pair = [nearby_root(SYS_GAIN,tau+d,omega,cost).real for d in (-.002,.002)]
        assert pair[0] < 0 < pair[1]
        root_real.append(pair)
    previous = (bounds[...,1]-bounds[...,0])/2
    late = (bounds[...,3]-bounds[...,2])/2
    for name, mask in (
        ("both_stable", (c > CRITICAL_COST+.02)&(effective < threshold-.015)),
        ("auditor_unstable_only", (c < CRITICAL_COST-.02)&(effective < threshold-.015)),
        ("delay_unstable_only", (c > CRITICAL_COST+.02)&(effective > threshold+.015)),
        ("both_unstable", (c < CRITICAL_COST-.02)&(effective > threshold+.015)),
    ):
        numeric.append({
            "regime": name, "cells": int(mask.sum()),
            "fraction_auditor_deficit_decreases": float(np.mean(rate_z[mask] < 0)),
            "fraction_wx_amplitude_decreases": float(np.mean(late[mask] < previous[mask])),
        })
    coupling_delays = hopf(SYS_GAIN,base_cost)[1]
    data.update(joint_costs=costs,joint_requested_delays=requested[:,0],
                joint_terminal=terminal,joint_extrema=bounds,joint_threshold=threshold[0],
                joint_root_real=np.array(root_real),joint_short_auditor_rate=short_rate)
    return {
        "condition": "Cp > 172/15 and tau < tau_c(20,Cp), with other parameters at benchmark and no adaptive fine",
        "gpu_grid": list(c.shape),
        "matching_auditor_growth_sign_at_T12": float(short_agreement.mean()),
        "matching_auditor_growth_sign_at_T40": float(np.mean((rate_z < 0) == expected_z)),
        "strictly_dual_stable_cells": int(np.sum((c>CRITICAL_COST)&(effective<threshold))),
        "near_equilibrium_grid_initialization": ["w*(Cp)+0.0002",.7998,0.,.99999],
        "regime_comparison_outside_0_015_delay_and_0_02_cost_boundary_bands": numeric,
        "tau_c_at_Cp_11_5_12_14_4": hopf(SYS_GAIN,np.array([11.5,12.,14.4]))[1].tolist(),
        "tau_c_min_max_over_Cp_11_5_to_14_4": [float(coupling_delays.min()),float(coupling_delays.max())],
        "max_quasipolynomial_residual_at_boundary": float(np.max(abs(qpoly(1j*freq,SYS_GAIN,threshold,c)))),
        "scipy_verified_costs": len(costs),
    },seconds+short_seconds


def render(data, metrics):
    style = load("baseline_figures", ROOT / "src/03_plot_figures.py")
    audit = load("audit_panel_alignment", AUDIT / "audit_panel_alignment.py")
    from matplotlib.lines import Line2D

    fig,axes = style.plt.subplots(1,3,figsize=(9.5,3.45))
    fig.subplots_adjust(left=.072,right=.985,bottom=.29,top=.88,wspace=.58)
    heat,bif,phase = axes
    color = heat.inset_axes([1.035,0,.04,1])
    gain, delay = data["map_gain"],data["map_delay"]
    amplitude = data["map_amplitude"]
    top = np.ceil(amplitude.max()*10)/10
    bar = style.vector_mesh(fig,heat,color,gain,delay,amplitude,"viridis",
                            (0,top),np.linspace(0,top,6))
    bar.set_label("Half-range of $x$",labelpad=4)
    smooth = np.linspace(gain[0],gain[-1],600)
    curve = hopf(smooth)[1]
    heat.axvline(SYS_GAIN,color="white",ls=style.DOT,lw=1,alpha=.9)
    heat.plot(smooth,curve,color="white",ls=style.DASH,lw=1.85)
    heat.plot(smooth,curve,color=style.THRESHOLD,ls=style.DASH,lw=1.05)
    threshold = float(hopf(SYS_GAIN)[1])
    heat.plot(SYS_GAIN,threshold,"o",ms=4.4,mec="white",mfc=style.THRESHOLD)
    heat.set(xlabel="Penalty gain $k_p$",ylabel=r"Enforcement delay $\tau$",
             xticks=[2,10,20,30,40],yticks=[0,.1,.2,.3,.4])
    style.heading(heat,"a","Late platform oscillation")

    tau = data["sweep_delay"]
    extrema = data["sweep_extrema"]
    bif.fill_between(tau,extrema[:,2],extrema[:,3],color=style.BLUE,alpha=.14,lw=0)
    for column,ls in ((2,style.DASH),(3,"-")):
        bif.plot(tau,extrema[:,column],color=style.BLUE,lw=1.25,ls=ls)
    bif.axvline(threshold,color=style.THRESHOLD,ls=style.DASH,lw=1.1)
    bif.axhline(.8,color=style.GRAY,ls=style.DOT,lw=.8,zorder=1)
    low = np.floor(extrema[:,2].min()*5)/5
    bif.set(xlabel=r"Enforcement delay $\tau$",ylabel="Platform compliance $x$",
            xlim=(0,.4),xticks=[0,.1,.2,.3,.4],ylim=(low-.035,1.035),
            yticks=np.arange(low,1.01,.2))
    bif.text(.025,.44,rf"$\tau_c={threshold:.4f}$",color=style.THRESHOLD)
    style.grid(bif,"y")
    style.heading(bif,"b",r"Late extrema at $k_p=20$")

    paths, t = data["gpu_traces"],data["gpu_time"]
    handles = []
    for index, col, show in ((0,style.BLUE,np.ones(t.shape,dtype=bool)),
                             (2,style.ORANGE,(t>=30))):
        w,x = paths[show,index,:2].T
        shown_time = t[show]
        line, = phase.plot(x,w,color=col,lw=1.25,ls="-",
                           label=rf"$\tau={data['trace_delay'][index]:.2f}$")
        handles.append(line)
        style.trajectory_arrow(phase,x,w,shown_time,.64 if index==0 else 31.40,col)
    phase.plot(.8,.5,marker="*",ms=10,mec="white",mfc=style.INK,zorder=5)
    phase.plot(.65,.35,marker="o",ms=4.5,mec=style.BLUE,mfc="white",zorder=5)
    phase.set(xlabel="Platform compliance $x$",ylabel="Government regulation $w$",
              xlim=(.19,1.025),ylim=(-.025,1.025),xticks=[.2,.4,.6,.8,1])
    style.grid(phase,"y")
    style.heading(phase,"c","Delay-induced phase orbits")
    style.shared_legend(fig,[Line2D([],[],color=style.THRESHOLD,ls=style.DASH,
                                  lw=1.1,label="Analytical Hopf curve"),
                             *handles,style.equilibrium_marker(label="$E^*$")],y=.085)
    style.note(fig,r"Late window $30\leq t\leq40$  |  Phase curves show the damped path and the delayed late orbit")
    out = HERE / "figures"
    out.mkdir(exist_ok=True)
    name = "fig10_delay_hopf_bifurcation"
    # The alignment tool recognizes bare letters. The baseline draws parentheses.
    labels = [ax.texts[-2] for ax in axes]
    original = [artist.get_text() for artist in labels]
    assert original == ["(a)","(b)","(c)"]
    try:
        for artist in labels:
            artist.set_text(artist.get_text()[1])
        audit.require_matplotlib_panel_alignment(
            fig,exclude_axes=[color],strict=True,require_panel_labels=True,
            json_out=out/f"{name}.alignment.json",
        )
    finally:
        for artist,label in zip(labels,original):
            artist.set_text(label)
    fig.savefig(out/f"{name}.pdf",dpi=300,bbox_inches="tight",pad_inches=.08)
    fig.savefig(out/f"{name}.png",dpi=200,bbox_inches="tight",pad_inches=.08)
    style.plt.close(fig)


def main():
    if sys.argv[1:] == ["--render-only"]:
        with np.load(HERE/"results.npz") as saved:
            render(saved,json.loads((HERE/"metrics.json").read_text(encoding="utf-8")))
        return
    started = perf_counter()
    np.random.seed(42)
    torch.manual_seed(42)
    analytic = verify_analytic()
    print(f"Analytic assertions passed: {len(analytic['assertions'])}",flush=True)
    gpu,kernel = stepper()
    torch.cuda.reset_peak_memory_stats()
    gpu_started = perf_counter()
    gain, delay = np.linspace(2,40,200),np.linspace(0,.45,200)
    gc,dc = np.meshgrid(gain,delay)
    terminal,bounds,grid_seconds = simulate(gpu,kernel,gc,dc,BASE.U0)
    bounds = bounds.reshape(200,200,4)
    grid, amplitude = map_summary(gc,dc,bounds)
    print(f"CUDA map finished in {grid_seconds:.3f} s",flush=True)
    data = dict(map_gain=gain,map_delay=delay,map_extrema=bounds,map_amplitude=amplitude,
                map_terminal=terminal.reshape(200,200,4))
    tau = np.linspace(0,.40,81)
    terminal,sweep_bounds,sweep_time = simulate(gpu,kernel,SYS_GAIN,tau,BASE.U0)
    data.update(sweep_delay=tau,sweep_terminal=terminal,sweep_extrema=sweep_bounds,
                sweep_effective_delay=np.rint(tau/DT)*DT)
    trace_delay = np.array([.18,.2412,.30])
    _,trace_bounds,trace_time,traces = simulate(gpu,kernel,SYS_GAIN,trace_delay,BASE.U0,trace=True)
    data.update(gpu_traces=traces,gpu_time=np.arange(len(traces))*DT,trace_delay=trace_delay)
    no_delay = gpu.ode([BASE.U0],BASE.parameter_rows(1),HORIZON)
    np.testing.assert_allclose(terminal[0],no_delay[0],atol=1e-11,rtol=0)
    joint,joint_time = joint_check(gpu,kernel,data)

    fine_tau = np.array([.23,.236,.240,.242,.244,.248,.255,.27,.30])
    initial = np.array([.5002,.7998,0.,1.])
    _,long_bounds,long_time = simulate(gpu,kernel,SYS_GAIN,fine_tau,initial,horizon=1200.)
    long_amplitude = (long_bounds[:,3]-long_bounds[:,2])/2
    early,late = (trace_bounds[:,i+1]-trace_bounds[:,i] for i in (0,2))
    assert late[0] < early[0] and late[2] > .05
    assert long_amplitude[2] < .003 and long_amplitude[4] > long_amplitude[2]
    data.update(local_long_delay=fine_tau,local_long_extrema=long_bounds)
    elapsed_gpu_section = perf_counter()-gpu_started
    events = dict(map=grid_seconds,sweep=sweep_time,traces=trace_time,joint=joint_time,
                  local_long=long_time)
    allocation = torch.cuda.max_memory_allocated()
    reserved = torch.cuda.max_memory_reserved()
    assert reserved < 2_000_000_000
    cpu_started = perf_counter()
    cpu = validate_cpu(trace_delay,traces,data)
    cpu_seconds = perf_counter()-cpu_started
    print(f"Independent dt=0.0005 CPU references passed in {cpu_seconds:.3f} s",flush=True)
    metrics = {
        "analytic": analytic, "map": grid, "joint": joint,
        "sweep": {"points": len(tau),"horizon": HORIZON,"window": [30.,40.],
                  "tau": tau.tolist(),"x_min": sweep_bounds[:,2].tolist(),
                  "x_max": sweep_bounds[:,3].tolist()},
        "local_long_sweep": {"horizon": 1200.,"near_face_initial": initial.tolist(),
                             "tau": fine_tau.tolist(),"late_amplitude": long_amplitude.tolist()},
        "cpu_cross_validation": {"dt": .0005,"wall_seconds": cpu_seconds,"cases": cpu},
        "meta": {"gpu_name": torch.cuda.get_device_name(), "pytorch_version": torch.__version__,
                 "dtype": "float64","dt": DT,"max_batch": BATCH,"initial_history": BASE.U0,
                 "cuda_event_seconds_by_experiment": events, "cuda_event_seconds_total": sum(events.values()),
                 "gpu_section_wall_seconds": elapsed_gpu_section,
                 "peak_torch_allocated_bytes": allocation,"peak_torch_reserved_bytes": reserved,
                 "lag_interpolation": "Cubic Hermite midpoint, constant prehistory, instantaneous RK4 at zero lag",
                 "seconds_through_computation": perf_counter()-started},
    }
    assert all(np.isfinite(array).all() for array in data.values())
    np.savez_compressed(HERE/"results.npz",**data)
    (HERE/"metrics.json").write_text(json.dumps(metrics,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    render(data,metrics)
    print(f"GPU wall time {elapsed_gpu_section:.3f} s, reserved {reserved:,} bytes; total {perf_counter()-started:.3f} s")


if __name__ == "__main__":
    main()
