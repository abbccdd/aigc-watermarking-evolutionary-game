"""Phase 2B numerical experiments. Run from any directory with CUDA PyTorch."""

import argparse
import ctypes as ct
import json
from pathlib import Path
from time import perf_counter
import runpy

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq, root
from scipy.signal import find_peaks
from scipy.special import expit, logit
from scipy.stats import qmc, t as student
import torch


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
SEED = 42
ODE_STEPS = (.005, .0025, .00125)
SDE_STEPS = (.025, .0125, .00625)
DTYPE = torch.float64
DEVICE = "cuda"

# One independent trajectory per lane. Use accepted-node state and derivative
# pairs to evaluate the delayed probability, including at the RK4 half stages.
KERNELS = r"""
__device__ double sigmoid(double v) { return 1.0/(1.0+exp(-v)); }
__device__ double clamp(double v, double high) {return fmin(high,fmax(0.,v));}

struct State { double w,x,c; };
struct Flow { State dv; double harm,cost,fp,cap; };

__device__ State add(State a, State b, double h) {
    return {a.w+h*b.w,a.x+h*b.x,a.c+h*b.c};
}

__device__ Flow flow(State v, double past, const double* p, int mode) {
    const double w=sigmoid(v.w), x=sigmoid(v.x), e=.25+.75*w;
    const double gain=p[4], d=p[2]-p[3], fine=clamp(4.+gain*(p[1]-past),16.);
    const double cw=4.*(.25+.75*p[0])*d;
    if (mode==0) {
        return {{3.*p[2]*(p[1]-x),e*d*fine-cw,0.},0.,0.,0.,0.};
    }
    const double c=sigmoid(v.c), fc=4.+2.*(1./3.-c), cg=.60+.325*2./3.;
    const double fpw=p[3]*e*fine, fpc=.1*e*fc;
    return {{2.4*(1.-x)+.325*(1.-c)-cg,e*d*fine-cw,e*.4*fc-1.},
            -4.*sigmoid(-v.x)-3.*sigmoid(-v.c),-cw*x-c-cg*w,
            -p[11]*(x*fpw+c*fpc),fmax(fpw,fpc)};
}

__device__ double past_x(int i, double stage, double delay_steps, double dt,
                         const double* p, const double* ring, int size, int mode) {
    const double j=i+stage-delay_steps;
    if (j<=0.) {
        if (mode==1) return p[8];
        return sigmoid(p[13]+p[7]*cos(p[6]*j*dt+p[9]));
    }
    const int k=(int)floor(j);
    const double f=j-k;
    const double* a=ring+2*(k%size);
    const double* b=ring+2*((k+1)%size);
    return a[0]+f*(dt*a[1]+f*(3.*(b[0]-a[0])-dt*(2.*a[1]+b[1])
          +f*(2.*(a[0]-b[0])+dt*(a[1]+b[1]))));
}

extern "C" __global__ void integrate(const double* params, double* state, double* history,
                                      double* paths, int n, int size, int samples, int stride,
                                      int start, int stop, int mode, double dt) {
    const int j=blockDim.x*blockIdx.x+threadIdx.x;
    if (j>=n) return;
    const double* p=params+14*j;
    double* s=state+7*j;
    double* ring=history+2*size*j;
    double* path=paths+3*samples*j;
    State v={s[0],s[1],s[2]};
    double harm=s[3],cost=s[4],fp=s[5],cap=s[6];
    const double delay_steps=p[5]/dt;
    for(int i=start; i<stop; ++i) {
        const double a=past_x(i,0.,delay_steps,dt,p,ring,size,mode);
        const double b=past_x(i,.5,delay_steps,dt,p,ring,size,mode);
        const double d=past_x(i,1.,delay_steps,dt,p,ring,size,mode);
        const Flow k1=flow(v,a,p,mode);
        const Flow k2=flow(add(v,k1.dv,dt/2.),b,p,mode);
        const Flow k3=flow(add(v,k2.dv,dt/2.),b,p,mode);
        const Flow k4=flow(add(v,k3.dv,dt),d,p,mode);
        const double x=sigmoid(v.x);
        if (i%stride==0) {
            double* row=path+3*(i/stride);
            row[0]=sigmoid(v.w); row[1]=x; row[2]=sigmoid(v.c);
        }
        double* node=ring+2*(i%size);
        node[0]=x; node[1]=x*sigmoid(-v.x)*k1.dv.x;
        v=add(add(add(add(v,k1.dv,dt/6.),k2.dv,dt/3.),k3.dv,dt/3.),k4.dv,dt/6.);
        if (mode==1) {
            const double q=exp(-p[10]*dt*i), m=exp(-p[10]*dt/2.);
            harm+=dt*q*(k1.harm+2.*m*(k2.harm+k3.harm)+m*m*k4.harm)/6.;
            cost+=dt*q*(k1.cost+2.*m*(k2.cost+k3.cost)+m*m*k4.cost)/6.;
            fp+=dt*q*(k1.fp+2.*m*(k2.fp+k3.fp)+m*m*k4.fp)/6.;
            cap=fmax(cap,k1.cap);
        }
    }
    if (stop%stride==0) {
        double* row=path+3*(stop/stride);
        row[0]=sigmoid(v.w); row[1]=sigmoid(v.x); row[2]=sigmoid(v.c);
    }
    s[0]=v.w; s[1]=v.x; s[2]=v.c; s[3]=harm; s[4]=cost; s[5]=fp; s[6]=cap;
}

__device__ double welfare(double x,double a,double b,double xi,double h,double gain,
                          double f0,double cw,double delta,double* dx) {
    const double f=clamp(f0+gain*(.70-x),6.);
    *dx=x*(1.-x)*(delta*f-cw);
    return -2.6*(1.-x)-cw*x-.10-.32*xi-.05*(1.-h)-.48*b*x*f*f/8.;
}

extern "C" __global__ void sobol_welfare(const double* design,double* result,int n,double dt) {
    const int j=blockDim.x*blockIdx.x+threadIdx.x;
    if(j>=n) return;
    const double* p=design+8*j;
    const double a=p[0], b=p[1]+(1.-p[1])*p[2]*.70, h=p[3], xi=p[4];
    const double delta=a*(1.-h+xi*h)-b, gain=p[5], f0=p[6], cw=p[7];
    double total=0.;
    const int steps=(int)round(12./dt);
    const double half_decay=exp(-.06*dt/2.);
    for(int r=0;r<3;++r) {
        double x=.15+.25*r, q=1.;
        for(int i=0;i<steps;++i) {
            double k1,k2,k3,k4;
            const double a1=welfare(x,a,b,xi,h,gain,f0,cw,delta,&k1);
            const double a2=welfare(x+dt*k1/2.,a,b,xi,h,gain,f0,cw,delta,&k2);
            const double a3=welfare(x+dt*k2/2.,a,b,xi,h,gain,f0,cw,delta,&k3);
            const double a4=welfare(x+dt*k3,a,b,xi,h,gain,f0,cw,delta,&k4);
            x+=dt*(k1+2.*(k2+k3)+k4)/6.;
            total+=dt*q*(a1+2.*half_decay*(a2+a3)+half_decay*half_decay*a4)/6.;
            q*=half_decay*half_decay;
        }
    }
    result[j]=total/3.;
}
"""


class CudaKernels:
    """Compile with the NVRTC shipped with PyTorch and launch on its stream."""

    def __init__(self):
        torch.cuda.init()
        torch.empty(1, device=DEVICE)
        library = Path(torch.__file__).parent / "lib"
        self.nvrtc = ct.CDLL(str(next(library.glob("nvrtc64_*_0.dll"))))
        self.driver = ct.WinDLL("nvcuda.dll")
        self.driver.cuLaunchKernel.argtypes = [
            ct.c_void_p, *([ct.c_uint] * 7), ct.c_void_p,
            ct.POINTER(ct.c_void_p), ct.c_void_p,
        ]
        source = ct.c_void_p()
        self.check(self.nvrtc.nvrtcCreateProgram(
            ct.byref(source), KERNELS.encode(), b"phase2b.cu", 0, None, None))
        major, minor = torch.cuda.get_device_capability()
        options = (ct.c_char_p * 2)(f"--gpu-architecture=sm_{major}{minor}".encode(), b"--fmad=false")
        try:
            status = self.nvrtc.nvrtcCompileProgram(source, len(options), options)
            if status:
                size = ct.c_size_t()
                self.check(self.nvrtc.nvrtcGetProgramLogSize(source, ct.byref(size)))
                log = ct.create_string_buffer(size.value)
                self.check(self.nvrtc.nvrtcGetProgramLog(source, log))
                raise RuntimeError(log.value.decode())
            size = ct.c_size_t()
            self.check(self.nvrtc.nvrtcGetCUBINSize(source, ct.byref(size)))
            cubin = ct.create_string_buffer(size.value)
            self.check(self.nvrtc.nvrtcGetCUBIN(source, cubin))
        finally:
            self.check(self.nvrtc.nvrtcDestroyProgram(ct.byref(source)))
        self.module = ct.c_void_p()
        self.check(self.driver.cuModuleLoadData(ct.byref(self.module), cubin))
        self.functions = {}
        for name in ("integrate", "sobol_welfare"):
            handle = ct.c_void_p()
            self.check(self.driver.cuModuleGetFunction(ct.byref(handle), self.module, name.encode()))
            self.functions[name] = handle

    @staticmethod
    def check(status):
        if status:
            raise RuntimeError(f"CUDA/NVRTC status {status}")

    def launch(self, name, n, *args):
        values = [
            ct.c_void_p(a.data_ptr()) if isinstance(a, torch.Tensor)
            else ct.c_double(a) if isinstance(a, float) else ct.c_int(a)
            for a in args
        ]
        packed = (ct.c_void_p * len(values))(*(ct.addressof(a) for a in values))
        threads = 64
        self.check(self.driver.cuLaunchKernel(
            self.functions[name], (n + threads - 1) // threads, 1, 1, threads, 1, 1,
            0, torch.cuda.current_stream().cuda_stream, packed, None))


def read_json(name):
    return json.loads((OUT / f"{name}.json").read_text(encoding="utf-8"))


def gpu(array):
    return torch.as_tensor(np.ascontiguousarray(array), device=DEVICE, dtype=DTYPE)


def dde(kernels, params, initial, dt, horizon, sample, mode):
    n = len(params)
    assert np.min(params[:, 5]) >= 2 * dt
    ring_size = int(np.ceil(np.max(params[:, 5]) / dt)) + 4
    stride, count = round(sample / dt), round(horizon / dt)
    paths = torch.empty((n, count // stride + 1, 3), dtype=DTYPE, device=DEVICE)
    history = torch.zeros((n, ring_size, 2), dtype=DTYPE, device=DEVICE)
    state = gpu(np.c_[logit(initial), np.zeros((n, 4))])
    parameters = gpu(params)
    for start in range(0, count, 8192):
        stop = min(start + 8192, count)
        kernels.launch("integrate", n, parameters, state, history, paths,
                       n, ring_size, paths.shape[1], stride, start, stop, mode, dt)
    return np.arange(paths.shape[1]) * (stride * dt), paths.cpu().numpy(), state[:, 3:].cpu().numpy()


def hopf_rows(point, omega, delay, amplitude, phase=0.):
    w, x, a, b, gain = point
    delay, amplitude, phase = np.broadcast_arrays(delay, amplitude, phase)
    n = delay.size
    columns = (w, x, a, b, gain, delay, omega, amplitude, x, phase, 0., 0., logit(w), logit(x))
    params = np.column_stack([np.broadcast_to(v, delay.shape).ravel() for v in columns])
    # q_x=1 and q_w=i*3*alpha*x*(1-x)/omega, in logit coordinates.
    w_shift = -3 * a * x * (1-x) / omega * amplitude * np.sin(phase)
    initial = np.column_stack((expit(logit(w)+w_shift), expit(logit(x)+amplitude*np.cos(phase)),
                               np.full(n, .5)))
    return params, initial


def tail_diagnostics(time, path, window):
    x = path[time >= time[-1]-window, 1]
    w = path[time >= time[-1]-window, 0]
    maxima = find_peaks(x, prominence=1e-10)[0]
    minima = find_peaks(-x, prominence=1e-10)[0]
    step = time[1]-time[0]

    def refine(y, indices):
        a, b, c = y[indices-1], y[indices], y[indices+1]
        curvature = a-2*b+c
        shift = np.divide(.5*(a-c),curvature,out=np.zeros_like(a),where=curvature!=0)
        return step*(indices+shift), b-.25*(a-c)*shift

    tp, xp = refine(x, maxima)
    _, xm = refine(x, minima)
    return dict(x_range=[float(x.min()), float(x.max())], w_range=[float(w.min()), float(w.max())],
                half_range=float(np.ptp(x)/2), peak_count=len(tp),
                amplitude=float((np.mean(xp)-np.mean(xm))/2) if len(xp) and len(xm) else None,
                period=float(np.mean(np.diff(tp))) if len(tp)>1 else None,
                period_cv=float(np.std(np.diff(tp))/np.mean(np.diff(tp))) if len(tp)>2 else None)


def hopf_experiment(kernels, round1, scout=False):
    old = round1["H4"]
    point_super = [.5, .75, .8, .2, 4.]
    point_sub = old["extremes_with_fd"][-1]["row"][:5]
    audit = runpy.run_path(str(ROOT/"src"/"01_sympy_audit.py"))
    results, arrays = {}, {}
    for label, point in (("super", point_super), ("sub", point_sub)):
        omega, critical, crossing, _, beta_derivative = audit["hopf_2d"](*point, fixed_cost=True)
        l1 = audit["normal_form_2d"](*point, omega, critical)
        if label == "super":
            relative = np.array([.006, .01, .016, .025, .04, .064, .10])
            amplitudes = np.full(len(relative), .25)
            phase = np.zeros(len(relative))
            horizon, window = 16000., 500.
        else:
            relative, amplitudes, phase = np.meshgrid(
                [-.12, -.06, -.03], [.01, .08, .18, .30, .42, .56, .75, 1., 1.4, 2., 3., 5.],
                [0., np.pi/2], indexing="ij")
            relative, amplitudes, phase = (v.ravel() for v in (relative, amplitudes, phase))
            horizon, window = 22000., 1200.
        p, start = hopf_rows(point, omega, critical*(1+relative), amplitudes, phase)
        result = dict(point=point, omega=omega, tau_c=critical, crossing=crossing, l1=l1,
                      d_tau_d_beta_fixed_cost=beta_derivative, horizon=horizon, tail_window=window,
                      history="Harmonic eigenfunction in logits; amplitude normalized on x_w logit.",
                      transverse_eigenvalues=[(.25+.75*point[0])*.4*4-2, .5*(1+point[0])/4-1, -(.6+.75*point[0]*
                          ((1-point[1])*point[2]+.5)/2)], runs=[])
        for dt in ODE_STEPS[:1] if scout else ODE_STEPS:
            time, path, _ = dde(kernels, p, start, dt, horizon, .25, 0)
            runs = [{"tau": float(delay), "relative_tau": float(rel), "initial_logit_amplitude": float(amp),
                     "phase": float(phi), "late": tail_diagnostics(time, line, window),
                     "preceding": tail_diagnostics(time[time <= horizon-window],
                         line[time <= horizon-window], window)}
                    for delay, rel, amp, phi, line in zip(p[:, 5], relative, amplitudes, phase, path)]
            for row in runs:
                tail, earlier = row["late"],row["preceding"]
                if tail["half_range"]<1e-5 and max(abs(v-point[1]) for v in tail["x_range"])<1e-5:
                    row["outcome"] = "equilibrium"
                elif (tail["half_range"]>.01 and tail["peak_count"]>=5 and tail["period_cv"]<.002
                      and abs(tail["half_range"]-earlier["half_range"])<.001):
                    row["outcome"] = "persistent_cycle"
                else:
                    row["outcome"] = "unresolved"
            item = dict(dt=dt, cases=runs)
            if label == "super":
                measured = np.array([r["late"]["amplitude"] for r in runs])
                gap = p[:, 5]-critical
                exp, constant = np.polyfit(np.log(gap[:5]), np.log(measured[:5]), 1)
                fixed = np.dot(np.sqrt(gap[:5]), measured[:5]) / gap[:5].sum()
                item.update(exponent=exp, coefficient=float(np.exp(constant)),
                            square_root_coefficient=fixed, fit_points=5)
            result["runs"].append(item)
            arrays[f"hopf_{label}_paths_{dt:g}"] = path[:, ::4, :2]
            arrays[f"hopf_{label}_tail_{dt:g}"] = path[:, time>=horizon-160, :2]
            print(label, dt, {name:sum(r["outcome"]==name for r in runs)
                              for name in ("equilibrium","persistent_cycle","unresolved")},
                  [(round(r["late"]["half_range"], 6),round(r["preceding"]["half_range"], 6))
                   for r in runs if r["outcome"]=="persistent_cycle"],flush=True)
        arrays[f"hopf_{label}_time"] = time[::4]
        arrays[f"hopf_{label}_tail_time"] = time[time>=horizon-160]
        arrays[f"hopf_{label}_design"] = np.column_stack((p[:, 5], relative, amplitudes, phase))
        w,x,alpha,beta,gain = point
        damp = gain*(alpha-beta)*(.25+.75*w)*x*(1-x)
        coupling = 9*alpha*(alpha-beta)*w*(1-w)*x*(1-x)
        real_parts = {}
        for tau in np.unique(p[:,5]):
            def characteristic(v):
                lam = v[0]+1j*v[1]
                polynomial = lam*lam+damp*lam*np.exp(-lam*tau)+coupling
                return [polynomial.real,polynomial.imag]
            fit = root(characteristic,[0,omega],tol=1e-11)
            assert np.linalg.norm(characteristic(fit.x))<1e-12
            real_parts[str(tau)] = float(fit.x[0])
        result["continued_hopf_pair_real_parts"] = real_parts
        results[label] = result
    return results, arrays


def h5_experiment(kernels, round1):
    audit = runpy.run_path(str(ROOT/"src"/"01_sympy_audit.py"))
    case = round1["H5"]["multi_peak"]
    beta, tau, discount, mu = (case[k] for k in ("beta", "delay", "r", "mu"))
    upper = brentq(lambda k: .9*audit["first_hopf_3d"](beta,k)[0]-tau, .01, 12)
    grid = np.linspace(0, upper, 401)

    def evaluate(gains, dt, sample=.025):
        n = len(gains)
        p = np.broadcast_to([.5,.75,.8,beta,0,tau,0,0,case["initial"][1],0,discount,mu,0,0],
                            (n,14)).copy()
        p[:,4] = gains
        return dde(kernels, p, np.broadcast_to(case["initial"],(n,3)), dt, 20., sample, 1)

    arrays, runs = {"h5_gain": grid}, []
    for dt in ODE_STEPS:
        time, _, values = evaluate(grid, dt)
        j = values[:,:3].sum(axis=1)
        assert (values[:,3]<3).all()
        peaks = find_peaks(j)[0]
        assert len(peaks)==2
        # Refine both maxima and the intervening minimum on independent dense local grids.
        valley = peaks[0]+np.argmin(j[peaks[0]:peaks[1]+1])
        candidates = np.stack([np.linspace(grid[i-1],grid[i+1],101) for i in (*peaks,valley)])
        _, _, dense = evaluate(candidates.ravel(),dt)
        dense_j = dense[:,:3].sum(axis=1).reshape(candidates.shape)
        idx = [int(dense_j[0].argmax()),int(dense_j[1].argmax()),int(dense_j[2].argmin())]
        key_gains = candidates[np.arange(3),idx]
        time, path, key_values = evaluate(key_gains,dt)
        # Three scalar bracket tests are independent of the peak-finding grid.
        neighbors = np.array([key_gains[:2]-.025,key_gains[:2],key_gains[:2]+.025]).T
        _, _, signs = evaluate(neighbors.ravel(),dt)
        bracket = signs[:,:3].sum(axis=1).reshape(2,3)
        assert (bracket[:,1,None]>bracket[:,[0,2]]).all()
        arrays[f"h5_welfare_{dt:g}"] = values
        arrays[f"h5_landmark_paths_{dt:g}"] = path
        runs.append(dict(dt=dt, landmarks=key_gains.tolist(), components=key_values[:,:3].tolist(),
                         J=key_values[:,:3].sum(axis=1).tolist(), fp_max=key_values[:,3].tolist(),
                         peak_bracket_J=bracket.tolist()))
        print("H5",runs[-1],flush=True)
    arrays["h5_time"] = time
    result = {k:case[k] for k in ("beta","delay","r","mu","initial")} | {
        "horizon":20., "gain_upper":upper, "false_penalty_cap":3.,
        "columns":["external_harm","compliance_and_regulation","false_penalty_deadweight","max_conditional_fine"],
        "runs":runs,
    }
    return result, arrays


def mean_ci(values, axis=-1):
    n = values.shape[axis]
    center = values.mean(axis=axis)
    half = student.ppf(.975,n-1)*values.std(axis=axis,ddof=1)/np.sqrt(n)
    return np.stack((center,center-half,center+half),axis=-1)


def empirical_experiment(bridge, roc):
    policy_names = ("social", "FPR_1pct", "Youden")
    controls = ("HT", "EMA", "report")
    case_names = [f"{key}__{scenario}" for key in ("kgw__paraphrase","cnn__composite")
                  for scenario in ("moderate","severe")]
    policies = []
    sde_shape = (len(case_names),len(policy_names),len(controls),5000)
    n = sde_shape[-1]
    cfg = bridge["parameters"]
    with np.load(OUT/"watermark_scores_empirical.npz") as scores:
        for case_name in case_names:
            case = bridge["optimization_cases"][case_name]
            method, attack, _ = case_name.split("__")
            gamma = case["scenario"]["gamma"]
            rows = []
            for rule in policy_names:
                record = case["social"] if rule=="social" else case["benchmarks"][rule]
                assert record["feasible"]
                th = record["threshold"]
                r0 = (scores[f"{method}__clean__negative"].astype(float)>=th).mean()
                clean = (scores[f"{method}__clean__positive"].astype(float)>=th).mean()
                attacked = (scores[f"{method}__{attack}__positive"].astype(float)>=th).mean()
                alpha, beta = 1-r0, 1-((1-gamma)*clean+gamma*attacked)
                assert np.allclose([alpha,beta],[record["alpha"],record["beta"]],atol=1e-14,rtol=0)
                if rule=="FPR_1pct":
                    assert r0<=.01 and roc["comparators"][method]["clean"]["at_fpr_le_1pct"]["fpr"]<=.01
                rows.append({k:record[k] for k in ("threshold","alpha","beta","xi","F0","k","welfare")}
                            | dict(r0=r0,r1_clean=clean,r1_attacked=attacked,
                                   mixed_recall=1-beta, controller_anchor=1-cfg["xref"]))
            policies.append(rows)

    initial = np.tile([.15,.4,.65], n//3+1)[:n]
    # One fixed-seed stratified shuffle assigns shared initial conditions.
    np.random.default_rng(SEED).shuffle(initial)
    arrays = {}
    metrics = ("J","end_x","end_z","raw_bias","raw_conditional_variance",
               "observation_clip","fine_cap","realized_deterrence_below_cost")

    def simulate(dt, dynamic):
        selected = [1,3] if dynamic else list(range(len(case_names)))
        shape = (len(selected),*sde_shape[1:])
        a,b,xi,f0,gain = (
            gpu([[policies[i][j][k] for j in range(len(policy_names))] for i in selected])[:,:,None,None]
            for k in ("alpha","beta","xi","F0","k")
        )
        h0,mu = (
            gpu([bridge["optimization_cases"][case_names[i]]["scenario"][key] for i in selected])[:,None,None,None]
            for key in ("h","mu_fp")
        )
        ref = cfg["xref"]
        cw,fmax,lfp = cfg["Cw"],cfg["Fmax"],cfg["Lfp"]
        fine_cap = torch.minimum(torch.full_like(b,fmax),lfp/b)
        report_ref = a*(1-h0)*(1-ref)+b*ref
        value = gpu(logit(initial))[None,None,None,:].expand(shape)
        audit = torch.logit(1-h0).expand(shape)
        ema = torch.full((shape[0],shape[1],n),1-ref,device=DEVICE,dtype=DTYPE)
        cost0 = cfg["Cg"]+cfg["c_xi"]*xi
        # Fix the RNG grid across step sizes. Summing fine increments gives
        # exact shared Brownian increments and preserves audit refresh times.
        generator = torch.Generator(device=DEVICE).manual_seed(SEED)
        rounds, base_step = 120, min(SDE_STEPS)
        micro = round(.1/base_step)
        group = round(dt/base_step)
        discount, sx, sz = .06, .08, (.10 if dynamic else 0.)
        total = torch.zeros((len(metrics),*shape),device=DEVICE,dtype=DTYPE)
        paths = []
        for i in range(rounds):
            x,deficit = value.sigmoid(),(-value).sigmoid()
            z,h = audit.sigmoid(),(-audit).sigmoid()
            p_s = a*deficit+b*x
            p_sup = a*h*deficit
            p_r = p_s-p_sup
            uniforms = torch.rand((32,1,1,1,n),generator=generator,device=DEVICE,dtype=DTYPE)
            reported = (uniforms<p_r).sum(0)/32
            found = ((uniforms>=p_r)&(uniforms<p_r+xi*p_sup)).sum(0)/32
            raw = (reported+found/xi-b)/(a-b)
            ema = np.exp(-.1/.4)*ema+(1-np.exp(-.1/.4))*raw[:,:,1]
            obs = torch.stack((raw[:,:,0],ema,reported[:,:,2]),dim=2)
            bounded = obs.clamp(0,1)
            centered = bounded - torch.cat((torch.full_like(report_ref,1-ref).expand(-1,-1,2,-1),
                                            report_ref),dim=2)
            # Enforce the same legal and due-process limits used by the
            # deterministic design, including when a noisy estimate overshoots.
            fine = torch.minimum((f0+gain*centered).clamp_min(0),fine_cap)
            total[3] += raw-deficit
            total[4] += (p_s*(1-p_s)+(1/xi-1)*p_sup)/(32*(a-b).square())
            total[5] += bounded!=obs
            total[6] += fine==fine_cap
            total[7] += (a*(1-h+xi*h)-b)*fine<cw
            increments = torch.randn((micro,2,1,1,1,n),generator=generator,device=DEVICE,dtype=DTYPE)
            increments = increments.reshape(-1,group,2,1,1,1,n).sum(1)*np.sqrt(base_step)

            def welfare(x, u, z):
                return -2.6*u-cw*x-cost0-cfg["Sa"]*z-mu*b*x*fine.square()/8

            for j,(dw,dz) in enumerate(increments):
                instant = welfare(x,deficit,z)
                delta = a*(1-h+xi*h)-b
                value = value+dt*(delta*fine-cw+sx*sx*(x-.5))+sx*dw
                if dynamic:
                    # Affine §4.3 S0 audit ledger, intercept anchored at x=.4.
                    audit_gap = a*(1-2*xi)*(x-.4)
                    audit = audit+dt*(audit_gap+sz*sz*(z-.5))+sz*dz
                x,deficit = value.sigmoid(),(-value).sigmoid()
                z,h = audit.sigmoid(),(-audit).sigmoid()
                now = i*.1+j*dt
                total[0] += .5*dt*np.exp(-discount*now)*(instant+np.exp(-discount*dt)*welfare(x,deficit,z))
            if (i+1)%5==0:
                paths.append(torch.stack((x.mean(-1),z.mean(-1)),dim=-1))
        total[1],total[2] = x,z
        total[3:] /= rounds
        return total.cpu().numpy(), torch.stack(paths).cpu().numpy(), selected

    runs = {}
    for label, dynamic in (("fixed_honesty",False),("evolving_honesty",True)):
        runs[label] = {}
        for dt in SDE_STEPS:
            raw, path, selected = simulate(dt,dynamic)
            arrays[f"sde_{label}_raw_{dt:g}"] = raw
            arrays[f"sde_{label}_paths_{dt:g}"] = path
            welfare = raw[0]
            differences = welfare[:,0,None]-welfare[:,1:]
            rows = {}
            for i,index in enumerate(selected):
                rows[case_names[index]] = dict(
                    summary=mean_ci(raw[:,i]).tolist(),
                    welfare_variance=welfare[i].var(axis=-1,ddof=1).tolist(),
                    paired_social_gains=mean_ci(differences[i]).tolist(),
                    paired_ema_vs_ht=mean_ci(welfare[i,:,1]-welfare[i,:,0]).tolist())
            runs[label][str(dt)] = rows
            print("SDE",label,dt,[(k,np.round(v["paired_social_gains"],3).tolist()) for k,v in rows.items()],flush=True)
        base = arrays[f"sde_{label}_raw_{SDE_STEPS[0]:g}"][0]
        for dt in SDE_STEPS[1:]:
            refined = arrays[f"sde_{label}_raw_{dt:g}"][0]
            for i,row in enumerate(runs[label][str(dt)].values()):
                row["paired_J_change_vs_0p025"] = mean_ci(refined[i]-base[i]).tolist()
                row["variance_ratio_vs_0p025"] = (refined[i].var(-1,ddof=1)/base[i].var(-1,ddof=1)).tolist()
    arrays["sde_initial_x"] = initial
    arrays["sde_time"] = .5*np.arange(1,25)
    return dict(cases=case_names,policy_order=policy_names,control_order=controls,metrics=metrics,
                settings=dict(batch_items=32,n_traj=5000,audit_refresh=.1,horizon=12.,discount=.06,
                              sigma_x=.08,sigma_z_evolving=.10,ema_time_constant=.4),
                policies=dict(zip(case_names,policies)),runs=runs), arrays


def gsa_experiment(kernels):
    names = ("alpha_w","beta_w_clean","gamma_rem","h","xi","k_w","F_w0","C_w")
    bounds = np.array([[.75,.98],[.03,.15],[.05,.45],[.25,.75],[.45,.95],[0,8],[.5,6],[.12,.55]])
    seeds = np.random.SeedSequence(SEED).generate_state(5)
    n = 2048
    all_design,all_response,all_indices,run_checks = [],[],[],[]
    for seed in seeds:
        uv = qmc.Sobol(16,scramble=True,seed=int(seed)).random_base2(11)
        a,b = uv[:,:8],uv[:,8:]
        joint = np.stack([a,b,*[np.column_stack((a[:,:i],b[:,i],a[:,i+1:]))
                                for i in range(8)]])
        design = qmc.scale(joint.reshape(-1,8),bounds[:,0],bounds[:,1])
        alpha,beta_clean,gamma,h,xi,gain,f0,cw = design.T
        beta = beta_clean+(1-beta_clean)*gamma*.70
        delta = alpha*(1-h+xi*h)-beta
        assert np.min(delta)>0
        e2 = delta-np.maximum(cw/6,cw*beta/1.35)
        # The audit slope is -1 and the §4.3 intercept anchors z*=1-h.
        # Anchor the platform cost to F0*delta for this spectral estimand.
        d = .25*delta*gain*(beta-alpha*(1-h))
        offdiag = .25*(f0*alpha*(1-xi)+delta*gain*.5*alpha)
        discriminant = d*d-4*offdiag*h*(1-h)
        spectral = .5*(d+np.sqrt(np.maximum(discriminant,0)))
        selected = np.arange(0,len(design),max(1,len(design)//64))

        def welfare_cuda(points, step):
            out = []
            for chunk in np.array_split(points,int(np.ceil(len(points)/5120))):
                gpu_points = gpu(chunk)
                result = torch.empty(len(chunk),dtype=DTYPE,device=DEVICE)
                kernels.launch("sobol_welfare",len(chunk),gpu_points,result,len(chunk),step)
                out.append(result.cpu().numpy())
            return np.concatenate(out)

        welfare = welfare_cuda(design,.005)
        refine = welfare_cuda(design[selected],.0025)
        run_checks.append(float(np.max(np.abs(refine-welfare[selected]))))
        response = np.column_stack((e2,spectral,welfare)).reshape(10,n,3)
        y_a,y_b = response[:2]
        variance = np.concatenate([y_a,y_b]).var(axis=0,ddof=1)
        # Jansen estimators use the same A-with-B_i hybrids for S_i and S_Ti.
        first = 1-np.mean((y_b-response[2:])**2,axis=1)/(2*variance)
        total = np.mean((y_a-response[2:])**2,axis=1)/(2*variance)
        assert np.array_equal(first[5,0],first[6,0]) and np.all(total[[5,6],0]==0)
        assert total[7,1] == 0
        all_design.append(design.reshape(10,n,8))
        all_response.append(response)
        all_indices.append(np.stack((first,total)).transpose(2,0,1))
        print("Sobol",int(seed), "variance",variance,"RK4 refinement",run_checks[-1],flush=True)
    stacks = np.stack(all_indices)
    indices = mean_ci(stacks,axis=0)
    return dict(parameters=names,bounds=bounds.tolist(),seeds=seeds.tolist(),n_base=n,
                metrics=["E2_slack","E4_reanchored_spectral_abscissa","discounted_welfare"],
                estimators=["first","total"],statistics=["mean","ci_low","ci_high"],
                mechanism=dict(attack_additional_miss_given_clean_hit=.70,
                               E4_cost="Re-anchored to F0*delta at x=.5 and z=1-h; C_w input inactive.",
                               J="S0 fixed-w=1 fixed-h mean-state controller, x0=.15,.40,.65, T=12, discount=.06."),
                estimates=indices.tolist(),welfare_step_refinement_inf=run_checks), {
                    "sobol_design":np.stack(all_design),"sobol_response":np.stack(all_response),
                    "sobol_each_scramble":stacks}


def frontiers(bridge, theory):
    cfg = bridge["parameters"]
    c, fmax, lfp = cfg["Cw"],cfg["Fmax"],cfg["Lfp"]
    h = np.linspace(0,1,301)
    beta = np.linspace(0,1,301)
    alpha, xi = theory["grid_2d"]["slice"]["alpha"], .5
    low, high = alpha*(1-h),alpha*(1-h+xi*h)
    fronts = np.minimum(high-c/fmax,high/(1+c/lfp))
    honest = min(alpha-c/fmax,alpha/(1+c/lfp))
    penalty = beta[:,None]+np.maximum(c/fmax,c*beta[:,None]/lfp)
    xi_min = np.maximum(0.,np.divide(penalty-low,alpha*h,out=np.full((len(beta),len(h)),np.inf),where=h>0))
    xi_min[:,0] = np.where(beta<=honest,0.,np.inf)
    return dict(alpha=alpha,xi=xi,Cw=c,Fmax=fmax,Lfp=lfp,honest_beta_max=honest), {
        "front_h":h,"front_beta":beta,"front_report":low,"front_deterrence":high,
        "front_e2":fronts,"front_xi_min":xi_min}


def step_reference(rhs,initial,tau,evaluate,history):
    """Independent CPU method of steps using adaptive DOP853 dense output."""
    segments, values = [],[]

    def delayed(t):
        if t<=0:
            return history(t)
        i = min(int(t/tau),len(segments)-1)
        return segments[i](t)[1]

    state = np.asarray(initial)
    for i in range(int(np.ceil(evaluate[-1]/tau))):
        lo,hi = i*tau,min((i+1)*tau,evaluate[-1])
        run = solve_ivp(lambda t,y:rhs(t,y,delayed(t-tau)),(lo,hi),state,
                        method="DOP853",rtol=2e-12,atol=3e-14,dense_output=True)
        assert run.success
        state = run.y[:,-1]
        segments.append(run.sol)
        mask = (evaluate>lo)&(evaluate<=hi)
        values.append(run.sol(evaluate[mask]).T if mask.any() else np.empty((0,len(state))))
    return np.vstack(([initial],*values)) if evaluate[0]==0 else np.vstack(values)


def independent_verification():
    result = read_json("phase2b_nonlinear_gsa_results")
    bridge = read_json("empirical_mechanism_bridge")
    checks = {}
    with np.load(OUT/"phase2b_arrays.npz") as data:
        for label in ("super","sub"):
            model = result["hopf"][label]
            w,x,alpha,beta,k = model["point"]
            d = alpha-beta
            omega = model["omega"]
            design = data[f"hopf_{label}_design"]
            cases = model["runs"][-1]["cases"]
            selected = [0,len(cases)-1] if label=="super" else [
                next(i for i,r in enumerate(cases) if r["relative_tau"]==-.06 and
                     r["initial_logit_amplitude"]==amp and r["phase"]==0)
                for amp in (.01,3.)]
            by_dt = []
            paths = [data[f"hopf_{label}_paths_{dt:g}"][selected,:201] for dt in ODE_STEPS]
            time = data[f"hopf_{label}_time"][:201]
            for j,index in enumerate(selected):
                tau,_,amp,phase = design[index]
                initial = [expit(logit(w)-3*alpha*x*(1-x)/omega*amp*np.sin(phase)),
                           expit(logit(x)+amp*np.cos(phase))]

                def rhs(t,y,past):
                    gov,share = y
                    return np.array([gov*(1-gov)*3*alpha*(x-share),
                        share*(1-share)*d*((.25+.75*gov)*np.clip(4+k*(x-past),0,16)-4*(.25+.75*w))])

                ref = step_reference(rhs,initial,tau,time,
                                     lambda t:expit(logit(x)+amp*np.cos(omega*t+phase)))
                by_dt.append([float(np.max(abs(ref-a[j]))) for a in paths])
            assert max(map(max,by_dt))<2e-6
            reference = model["runs"][-1]["cases"]
            coarse = model["runs"][0]["cases"]
            assert [c["outcome"] for c in coarse]==[c["outcome"] for c in reference]
            checks[label] = dict(dop853_max_probability_error=by_dt,
                max_coarse_to_fine_terminal_half_range_error=max(
                    abs(a["late"]["half_range"]-b["late"]["half_range"]) for a,b in zip(coarse,reference)),
                max_coarse_to_fine_cycle_period_error=max(
                    abs(a["late"]["period"]-b["late"]["period"]) for a,b in zip(coarse,reference)
                    if b["outcome"]=="persistent_cycle"))

        h5 = result["h5"]
        beta,tau,r,mu = (h5[k] for k in ("beta","delay","r","mu"))
        initial = np.r_[h5["initial"],0.,0.,0.]
        evaluated = []
        landmarks = h5["runs"][-1]
        for k in landmarks["landmarks"]:
            def rhs(t,y,past):
                w,x,c = y[:3]
                e = .25+.75*w
                f = np.clip(4+k*(.75-past),0,16)
                fc = 4+2*(1/3-c)
                cg = .6+.325*2/3
                cw = 2.5*(.8-beta)
                diff = np.array([2.4*(1-x)+.325*(1-c)-cg,e*(.8-beta)*f-cw,e*.4*fc-1])
                rate = np.array([-4*(1-x)-3*(1-c),-cw*x-c-cg*w,-mu*e*(x*beta*f+.1*c*fc)])
                return np.r_[y[:3]*(1-y[:3])*diff,np.exp(-r*t)*rate]

            ref = step_reference(rhs,initial,tau,np.array([0.,20.]),lambda t:initial[1])
            evaluated.append(ref[-1,3:])
        h5_error = np.max(abs(np.array(evaluated)-landmarks["components"]))
        assert h5_error<1e-8
        checks["h5_dop853_component_max_error"] = float(h5_error)
        witness_count = 0
        for scan in bridge["scans"].values():
            for row in scan["witnesses"]:
                penalty = row["alpha"]*(1-row["h"]+row["xi"]*row["h"])-row["beta"]
                report = np.linalg.eigvals(row["J_report"]).real.max()
                true = np.linalg.eigvals(row["J_truth"]).real.max()
                assert np.isclose(report,row["report_abscissa"]) and true<0<report
                assert np.isclose(penalty*row["F0"],bridge["parameters"]["Cw"])
                assert row["beta"]*row["F0"]<=bridge["parameters"]["Lfp"]+1e-9
                witness_count += 1
        assert witness_count==sum(len(scan["witnesses"]) for scan in bridge["scans"].values())
        checks["empirical_witnesses_recomputed"] = witness_count
        min_ci = np.inf
        pair_errors = []
        variance_ratios = []
        for label,runs in result["stochastic"]["runs"].items():
            core = data[f"sde_{label}_raw_{SDE_STEPS[0]:g}"][0]
            for dt in SDE_STEPS:
                welfare = data[f"sde_{label}_raw_{dt:g}"][0]
                for i,row in enumerate(runs[str(dt)].values()):
                    draws = welfare[i,0,None]-welfare[i,1:]
                    interval = student.interval(.95,draws.shape[-1]-1,loc=draws.mean(-1),
                                                scale=draws.std(-1,ddof=1)/np.sqrt(draws.shape[-1]))
                    assert np.allclose(np.asarray(interval),np.moveaxis(row["paired_social_gains"],-1,0)[1:])
                    min_ci = min(min_ci,float(interval[0].min()))
                    pair_errors.append(np.max(np.abs((welfare[i]-core[i]).mean(-1))))
                    variance_ratios.extend((welfare[i].var(-1,ddof=1)/core[i].var(-1,ddof=1)).ravel())
        checks["paired_sde"] = dict(min_nominal_ci_lower=min_ci,
            max_step_mean_change=float(max(pair_errors)),variance_ratio_range=list(map(float,[min(variance_ratios),max(variance_ratios)])))

        design,response = data["sobol_design"],data["sobol_response"]
        estimates = np.asarray(result["gsa"]["estimates"])
        assert design.shape==(5,10,2048,8) and response.shape==(5,10,2048,3)
        # Recompute E4 spectra with explicit eigenvalues, independent of the
        # discriminant implementation used for the full Sobol design.
        spectral_errors,welfare_errors = [],[]
        for p,noisy in zip(design[:,0,::193].reshape(-1,8),response[:,0,::193].reshape(-1,3)):
            a,b,gamma,h,xi,k,f0,cost = p
            b += (1-b)*gamma*.70
            delta = a*(1-h+xi*h)-b
            mat = [[.25*delta*k*(b-a*(1-h)),.25*(f0*a*(1-xi)+delta*k*a/2)],
                   [-h*(1-h),0]]
            spectral_errors.append(abs(np.linalg.eigvals(mat).real.max()-noisy[1]))

            def rhs(t,y):
                x = y[:3]
                f = np.clip(f0+k*(.7-x),0,6)
                wealth = -2.6*(1-x)-cost*x-.1-.32*xi-.05*(1-h)-.48*b*x*f*f/8
                return np.r_[x*(1-x)*(delta*f-cost),np.exp(-.06*t)*wealth]

            ref = solve_ivp(rhs,(0,12),[.15,.4,.65,0,0,0],rtol=1e-10,atol=1e-12,method="DOP853")
            assert ref.success
            welfare_errors.append(abs(ref.y[3:,-1].mean()-noisy[2]))
        assert max(spectral_errors)<1e-12 and max(welfare_errors)<1e-5
        a,b,c = response[:,0],response[:,1],response[:,2:]
        var = np.concatenate((a,b),axis=1).var(axis=1,ddof=1)
        # Saltelli's covariance estimator is a finite-sample cross-check of
        # the Jansen first-order result. Centre B to reduce sampling variance.
        s = ((b-b.mean(axis=1,keepdims=True))[:,None]*(c-a[:,None])).mean(axis=2)/var[:,None]
        checks["sobol"] = dict(max_eigval_error=float(max(spectral_errors)),
            max_welfare_dop853_error=float(max(welfare_errors)),
            max_first_order_difference_saltelli_vs_jansen=float(abs(s.mean(axis=0).T-estimates[:,0,:,0]).max()))
    (ROOT/"cache"/"phase2b_verification_metrics.json").write_text(
        json.dumps(checks,indent=2,allow_nan=False),encoding="utf-8")
    print(json.dumps(checks,indent=2),flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scout-hopf", action="store_true", help="Print a coarse-step diagnostic only.")
    parser.add_argument("--verify-only",action="store_true",help="Independently verify saved results on CPU.")
    args = parser.parse_args()
    if args.verify_only:
        independent_verification()
        return
    began = perf_counter()
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    torch.cuda.reset_peak_memory_stats()
    kernels = CudaKernels()
    round1 = read_json("sympy_audit_results")
    hopf, arrays = hopf_experiment(kernels, round1, args.scout_hopf)
    if args.scout_hopf:
        return
    h5, h5_arrays = h5_experiment(kernels, round1)
    arrays.update(h5_arrays)
    bridge,roc,theory = (read_json(name) for name in ("empirical_mechanism_bridge",
                         "watermark_roc_summary","theory_e2_e4_xi_results"))
    stochastic, data = empirical_experiment(bridge,roc)
    arrays.update(data)
    gsa, data = gsa_experiment(kernels)
    arrays.update(data)
    e2, data = frontiers(bridge,theory)
    arrays.update(data)
    science_seconds = perf_counter()-began
    np.savez_compressed(OUT/"phase2b_arrays.npz",**arrays)
    result = dict(hopf=hopf,h5=h5,stochastic=stochastic,gsa=gsa,e2_frontier=e2,
                  run=dict(seed=SEED,gpu=torch.cuda.get_device_name(),torch=str(torch.__version__),
                           seconds=perf_counter()-began,computation_seconds=science_seconds,
                           peak_cuda_allocated_mib=torch.cuda.max_memory_allocated()/2**20))
    (OUT/"phase2b_nonlinear_gsa_results.json").write_text(
        json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf-8")
    print(result["run"], flush=True)


if __name__ == "__main__":
    main()
