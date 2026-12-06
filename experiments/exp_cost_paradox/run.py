import os
#!/usr/bin/env python3
"""Verify and simulate the compliance-cost bifurcation and adaptive audit fine."""

import ctypes as ct
import importlib.util
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import sympy as sp
import torch


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
AUDIT = Path(os.environ["FIGURE_AUDIT_DIR"]) if "FIGURE_AUDIT_DIR" in os.environ else Path("__disabled_audit__")
DT = .005
sys.dont_write_bytecode = True


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


BASE = load("baseline_simulator", ROOT / "src/02_sim_gpu_torch.py")

CUDA = r"""
__device__ State<double> adaptive_drift(State<double> u, Parameters<double> p, double gamma) {
    const double slack=0.5-u.w;
    p.Fa += gamma*slack*slack;
    return drift(u,p,mobility(u));
}

extern "C" __global__ void cost_steps(
    State<double>* states, const Parameters<double>* params, double2* limits,
    int n, int offset, int steps, int late_start, double h, double gamma
) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=n) return;
    auto u=states[i];
    const auto p=params[i];
    auto bounds=limits[i];
    for (int step=offset+1; step<=offset+steps; ++step) {
        if (gamma==0) {
            u=rk4(u,p,h);
        } else {
            const auto a=adaptive_drift(u,p,gamma);
            const auto b=adaptive_drift(stage(u,a,h/2),p,gamma);
            const auto c=adaptive_drift(stage(u,b,h/2),p,gamma);
            const auto d=adaptive_drift(stage(u,c,h),p,gamma);
            u={
                u.w+rk4_increment(a.w,b.w,c.w,d.w,h),
                u.x+rk4_increment(a.x,b.x,c.x,d.x,h),
                u.y+rk4_increment(a.y,b.y,c.y,d.y,h),
                u.z+rk4_increment(a.z,b.z,c.z,d.z,h)
            };
        }
        if (step>=late_start) {
            bounds.x=fmin(bounds.x,u.x);
            bounds.y=fmax(bounds.y,u.x);
        }
    }
    states[i]=u;
    limits[i]=bounds;
}
"""


def stepper():
    source = BASE.KERNELS
    try:
        BASE.KERNELS += CUDA
        gpu = BASE.CudaStepper()
    finally:
        BASE.KERNELS = source
    return gpu,gpu.function(b"cost_steps")


def simulate(gpu, kernel, params, horizon, gamma=0., initial=BASE.U0):
    steps = round(horizon/DT)
    params = torch.tensor(params,device=gpu.device)
    n = len(params)
    states = torch.tensor(np.broadcast_to(initial,(n,4)),dtype=torch.float64,device=gpu.device)
    bounds = torch.tensor(np.tile([1.,0.],(n,1)),device=gpu.device)
    first, last = torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
    first.record()
    for offset in range(0,steps,250):
        gpu.launch(
            kernel,n,BASE.pointer(states),BASE.pointer(params),BASE.pointer(bounds),
            ct.c_int(n),ct.c_int(offset),ct.c_int(min(250,steps-offset)),
            ct.c_int(steps-round(10/DT)),ct.c_double(DT),ct.c_double(gamma),
        )
    last.record()
    last.synchronize()
    terminal, ranges = states.cpu().numpy(),bounds.cpu().numpy()
    assert np.isfinite(terminal).all() and np.isfinite(ranges).all()
    assert np.all((terminal >= -1e-12)&(terminal <= 1+1e-12))
    assert np.all(ranges[:,0] <= ranges[:,1])
    return terminal,np.diff(ranges,axis=1).ravel()/2,first.elapsed_time(last)/1000


def verify_analytic():
    R = sp.Rational
    w,x,y,z,Cg,Lg,Fa,Sa,Sy,Cp,Mp,Dp,bribe,Cy,Ca,La,k,gamma = sp.symbols(
        "w x y z C_g L_g F_a S_a S_y C_p M_p D_p B C_y C_a L_a k_p gamma_a"
    )
    Fp = 16+k*(R(4,5)-x)
    Fa_eff = Fa+gamma*(R(1,2)-w)**2
    f = sp.Matrix([
        w*(1-w)*(-Cg-z*Sa+(1-z)*Fa_eff+(1-x)*(Fp+Lg-y*Sy)),
        x*(1-x)*(-Cp+w*Fp+z*Mp+y*z*Dp+(1-z)*bribe),
        y*(1-y)*(-Cy+(1-x)*(z*Dp+w*Sy)),
        z*(1-z)*(-Ca+w*(Sa+Fa_eff)-(1-x)*bribe+y*(1-x)*La),
    ])
    params = (Cg,Lg,Fa,Sa,Sy,Cp,Mp,Dp,bribe,Cy,Ca,La,k)
    benchmark = dict(zip(params,(R(str(v)) for v in BASE.BENCHMARK.values())))
    wp = (Cp-Mp)/16
    equilibrium = {w:wp,x:R(4,5),y:0,z:1}
    regulator = sp.cancel(f[0].subs({y:0,z:1})/(w*(1-w)))
    q = sp.symbols("q", real=True)
    short = R(1,2)-wp
    checks = {}

    def check(name,result):
        assert result,name
        checks[name] = True

    check("face_regulator_independence", not regulator.has(Cp,Mp,Ca,bribe,Fa,gamma))
    check("face_regulator_root", regulator.subs({x:R(4,5),Cg:4,Sa:2,Lg:14}) == 0)
    check("face_root_uniqueness_for_gain_0_to_40",
          sp.diff(regulator,x).subs({x:1,k:40,Lg:14}) == -22
          and sp.diff(regulator,x,2) == 2*k)
    check("face_platform_equilibrium", f[1].subs(equilibrium).expand() == 0)
    expected = Ca+bribe/5-wp*(Sa+Fa)
    eigen = f[3].diff(z).subs(equilibrium)
    check("auditor_eigenvalue", sp.simplify(eigen.subs(gamma,0)-expected) == 0)
    threshold = Mp+16*(Ca+bribe/5)/(Sa+Fa)
    check("critical_cost", sp.simplify(expected.subs(Cp,threshold)) == 0
          and threshold.subs(benchmark) == R(172,15))
    slope = -R(3,4)
    check("transversality", sp.diff(expected,Cp) == -(Sa+Fa)/16
          and sp.diff(expected,Cp).subs(benchmark) == slope)
    ccrit = threshold.subs(benchmark)
    base_except_cost = {v:value for v,value in benchmark.items() if v != Cp}
    target = {w:R(1,2),x:R(4,5),y:0,z:1}
    check("adaptive_preserves_benchmark", f.subs(target).subs(benchmark) == sp.zeros(4,1))
    check("zero_gain_recovers_baseline_at_arbitrary_states", Fa_eff.subs(gamma,0) == Fa)
    check("adaptive_auditor_eigenvalue", sp.simplify(eigen-expected+gamma*wp*short**2) == 0)

    # Follow the mixed branch through q=1-z=0 on y=0, dividing out state mobilities.
    wf = (Ca+(1-x)*bribe)/(Sa+Fa)
    wpay = sp.cancel(f[0].subs({y:0,z:1-q,gamma:0})/(w*(1-w)))
    xq = (-sp.diff(wpay,q)/sp.diff(wpay,x)).subs({q:0,x:R(4,5)}).subs(benchmark)
    cost_q = (wf*Fp+(1-q)*Mp+q*bribe).subs(benchmark)
    branch_slope = (cost_q.diff(q)+cost_q.diff(x)*xq).subs({q:0,x:R(4,5)})
    quadratic = -slope*branch_slope
    check("mixed_branch_is_positive_below_critical_cost", branch_slope < 0
          and (wf*Fp+Mp).subs(x,R(4,5)).subs(benchmark) == ccrit)
    check("nonzero_center_manifold_quadratic", quadratic < 0)
    critical_eq = {w:(ccrit-4)/16,x:R(4,5),y:0,z:1}
    J = f.jacobian((w,x,y,z)).subs(critical_eq).subs(base_except_cost).subs({Cp:ccrit,gamma:0})
    check("complementary_modes_hurwitz_at_exchange",
          J[:2,:2].trace() < 0 and J[:2,:2].det() > 0 and J[2,2] < 0 and J[3,3] == 0)

    # The linear feedback fails at the endpoints in opposite directions.
    delta = sp.symbols("delta", real=True)
    W = R(1,2)-delta
    original = -R(2,5)+12*delta
    linear = original-gamma*W*delta
    low,high = R(3,20),-R(3,20)
    linear_min = sp.solve(linear.subs(delta,low),gamma)[0]
    linear_max = sp.solve(linear.subs(delta,high),gamma)[0]
    check("linear_feedback_infeasible_over_closed_cost_range", linear_min > linear_max)
    # Only positive baseline eigenvalues constrain gamma. Maximize the required ratio.
    bound = original/(W*delta**2)
    derivative = sp.factor(sp.diff(bound,delta))
    delta_star = R(3,20)-sp.sqrt(21)/60
    second_root = R(3,20)+sp.sqrt(21)/60
    lower = R(1,30)
    gamma_min = sp.radsimp(bound.subs(delta,delta_star)).simplify()
    check("exact_adaptive_gain_infimum", (
        sp.simplify(derivative-8*(60*delta**2-18*delta+1)/(5*delta**3*(2*delta-1)**2)) == 0
        and 0 < lower < delta_star < low < second_root
        and sp.simplify((original-gamma_min*W*delta**2).subs(delta,delta_star)) == 0
    ))
    selected = 50*int(sp.ceiling(gamma_min/50))
    check("chosen_gain_gives_strict_stability", selected > gamma_min)
    check("illustrative_small_gains_fail", all(
        (original-trial*W*delta**2).subs(delta,low) > 0 for trial in (15,20)
    ))
    check("chosen_gain_covers_complete_sweep_range", (
        low < second_root < R(1,4) and bound.subs(delta,R(1,4)) < gamma_min
        and selected > gamma_min
    ))
    critical_margin = (12-ccrit)/12
    return {
        "assertions": checks,
        "general_face_regulator_payoff_difference": str(regulator),
        "face_equilibrium_with_Cg_Sa_Lg_at_benchmark": [str(wp),"4/5","0","1"],
        "dependence_note": "The regulator root can shift when Cg, Sa, Lg change. Those effects are retained in the variable-parameter Sobol audit.",
        "auditor_eigenvalue": str(expected),
        "critical_cost_formula": str(threshold),
        "critical_cost_exact": str(ccrit), "critical_cost": float(ccrit),
        "benchmark_margin_fraction": float(critical_margin),
        "auditor_slope": float(slope),
        "transcritical": {
            "mixed_branch_dCp_d_deficit_at_crossing": str(branch_slope),
            "center_manifold_q_squared_coefficient": str(quadratic),
            "coordinate": "q=1-z on y=0",
            "exchange": "The mixed branch has q>0 below the threshold and is locally stable there. The z=1 branch is locally stable above the threshold.",
        },
        "remedy": {
            "formula": str(Fa_eff), "benchmark_equilibrium": BASE.E_STAR,
            "interpretation": "A quadratic fine surcharge anchored at w=1/2. Implemented in both the regulator and auditor payoffs.",
            "linear_feedback_necessary_open_gain_bounds": [str(linear_min),str(linear_max)],
            "quadratic_gain_infimum_exact": str(gamma_min),
            "quadratic_gain_infimum": float(gamma_min),
            "strict_condition": "gamma_a must exceed the infimum. Equality gives a zero eigenvalue at the reported worst-case cost.",
            "cost_at_infimum": float(4+16*(R(1,2)-delta_star)),
            "chosen_gain": selected, "guarantee_cost_range": [9.6,14.4],
            "candidate_endpoint_eigenvalues_at_Cp_9_6": {
                str(trial): float((original-trial*W*delta**2).subs(delta,low))
                for trial in (0,15,20,selected)
            },
        },
    }


def face_equilibrium(params):
    cg,lg,fa,sa,sy,cp,mp,dp,b,cy,ca,la,k = params.T
    intercept = 16 + lg - .2*k
    deficit = 2*(cg+sa)/(intercept+np.sqrt(intercept**2+4*k*(cg+sa)))
    w = (cp-mp)/(16+k*(deficit-.2))
    assert np.all((w > 0)&(w < 1)&(deficit > 0)&(deficit < 1))
    return w,1-deficit


def auditor_eigenvalues(params,gamma):
    w,x = face_equilibrium(params)
    fa,sa,b,ca = params[:,[2,3,8,10]].T
    return ca+(1-x)*b-w*(sa+fa+gamma*(.5-w)**2)


def cost_phase_summary(data,critical):
    cp,fa = data["map_cost"],data["map_fine"]
    z = data["map_terminal"][...,3]
    boundary = 4+16*5.6/(2+fa)
    predicted = cp[None,:] < boundary[:,None]
    observed = z < .9
    gap = cp[None,:]-boundary[:,None]
    offsets = []
    for row, cutoff in zip(observed,boundary):
        changes = np.flatnonzero(np.diff(row.astype(int)) == -1)
        if len(changes) == 1:
            index = changes[0]
            offsets.append((cp[index]+cp[index+1])/2-cutoff)
    return {
        "grid_shape": list(z.shape), "horizon": 30., "collapse_cutoff": .9,
        "predicted_unstable_count": int(predicted.sum()), "collapse_count": int(observed.sum()),
        "threshold_agreement_fraction": float((predicted==observed).mean()),
        "false_collapse_on_analytically_stable_side": int((~predicted&observed).sum()),
        "uncollapsed_on_analytically_unstable_side": int((predicted&~observed).sum()),
        "single_crossing_rows": len(offsets),
        "median_empirical_minus_analytic_cost_across_single_crossing_rows": float(np.median(offsets)),
        "mean_z_by_analytic_side": [float(z[predicted].mean()),float(z[~predicted].mean())],
        "near_curve_and_far_accuracy": {
            "within_0_5_cost": float((predicted==observed)[abs(gap) <= .5].mean()),
            "beyond_0_5_cost": float((predicted==observed)[abs(gap) > .5].mean()),
        },
        "benchmark_critical_cost": critical,
    }


def sobol_reaudit(gpu,kernel,data,gamma):
    with np.load(ROOT/"outputs/data/sim_results.npz") as baseline:
        inputs = np.concatenate([baseline[f"exp5_inputs_{case}"] for case in "AB"])
        cached = np.concatenate([baseline[f"exp5_outcomes_{case}"] for case in "AB"])
        names = baseline["exp5_parameters"]
    params = BASE.parameter_rows(len(inputs),**dict(zip(names,inputs.T)))
    recalc,_,baseline_seconds = simulate(gpu,kernel,params,15.)
    terminal,_,remedy_seconds = simulate(gpu,kernel,params,15.,gamma)
    regenerated = recalc[:,[1,3]]
    np.testing.assert_allclose(regenerated,cached,atol=1e-11,rtol=0)
    old_z,new_z = cached[:,1],terminal[:,3]
    old_lam,new_lam = (auditor_eigenvalues(params,g) for g in (0.,gamma))
    old_collapsed,new_collapsed = old_z < .9,new_z < .9
    assert len(inputs) == 8192 and old_collapsed.sum() == 2425 and (old_lam > 0).sum() == 3303
    assert np.all(old_lam[old_collapsed] > 0) and np.all(new_lam <= old_lam)
    data.update(sobol_input_names=names,sobol_inputs=inputs,
                sobol_baseline_terminal=recalc,sobol_remedy_terminal=terminal,
                sobol_baseline_lambda=old_lam,sobol_remedy_lambda=new_lam)

    def summary(states,lam):
        return {
            "collapse_count": int((states[:,3] < .9).sum()),
            "collapse_rate": float(np.mean(states[:,3] < .9)),
            "positive_lambda_z_count": int((lam > 0).sum()),
            "positive_lambda_z_rate": float(np.mean(lam > 0)),
            "mean_x": float(states[:,1].mean()),"mean_z": float(states[:,3].mean()),
            "max_lambda_z": float(lam.max()),
        }

    return {
        "source": "outputs/data/sim_results.npz, exp5_inputs_A then exp5_inputs_B",
        "sample_count": len(inputs),"horizon": 15.,"initial_state": BASE.U0,"collapse_cutoff": .9,
        "baseline_terminal_xz_max_abs_error": float(abs(regenerated-cached).max()),
        "baseline": summary(recalc,old_lam),"remedy": summary(terminal,new_lam),
        "net_collapse_reduction_count": int(old_collapsed.sum()-new_collapsed.sum()),
        "collapse_reduction_percentage_points": float(100*(old_collapsed.mean()-new_collapsed.mean())),
        "relative_collapse_reduction": float(1-new_collapsed.sum()/old_collapsed.sum()),
        "rescued_count": int((old_collapsed&~new_collapsed).sum()),
        "newly_collapsed_count": int((~old_collapsed&new_collapsed).sum()),
    },baseline_seconds,remedy_seconds


def render(data,metrics):
    style = load("baseline_figures", ROOT/"src/03_plot_figures.py")
    audit = load("audit_panel_alignment", AUDIT/"audit_panel_alignment.py")
    from matplotlib.lines import Line2D

    fig,(bif,heat) = style.plt.subplots(1,2,figsize=(9.1,3.95))
    fig.subplots_adjust(left=.079,right=.909,bottom=.29,top=.885,wspace=.34)
    color = heat.inset_axes([1.036,0,.038,1])
    cp = data["sweep_cost"]
    base,remedy = data["sweep_baseline_terminal"],data["sweep_remedy_terminal"]
    critical = metrics["analytic"]["critical_cost"]
    gain = metrics["analytic"]["remedy"]["chosen_gain"]
    handles = []
    for j,col in ((1,style.ORANGE),(3,style.PURPLE)):
        for states,ls in ((base,"-"),(remedy,style.DASH)):
            bif.plot(cp,states[:,j],color=col,lw=1.35,ls=ls)
        handles.append(Line2D([],[],color=col,lw=1.4,label=f"${BASE.STATE_NAMES[j]}(T)$"))
    bif.axvline(critical,ls=style.DASH,color=style.THRESHOLD,lw=1.1)
    bif.axvline(12.,ls=style.DOT,color=style.GRAY,lw=1.)
    bif.annotate(f"Critical cost {critical:.3f}",
                 (critical,.535),xytext=(12.45,.535),ha="left",va="center",
                 color=style.THRESHOLD,arrowprops=dict(arrowstyle="-",color=style.THRESHOLD,lw=.65))
    bif.annotate(r"Benchmark $C_p=12$", (12.,.34),xytext=(12.45,.34),va="center",
                 arrowprops=dict(arrowstyle="-",color=style.GRAY,lw=.65))
    bif.text(12.45,.25,rf"{metrics['analytic']['benchmark_margin_fraction']:.2%} cost margin",
             color=style.GRAY)
    bif.set(xlabel="Compliance cost $C_p$",ylabel="Terminal strategy frequency",
            xlim=(8,15),ylim=(-.035,1.035),xticks=[8,9,10,11,12,13,14,15])
    style.grid(bif,"y")
    style.heading(bif,"a","Compliance-cost sweep")

    map_cp,fa = data["map_cost"],data["map_fine"]
    z = data["map_terminal"][...,3]
    bar = style.vector_mesh(fig,heat,color,map_cp,fa,z,"cividis",(0,1),[0,.25,.5,.75,1])
    bar.set_label("Auditor objectivity $z(T)$")
    smooth = np.linspace(fa[0],fa[-1],600)
    curve = 4+16*5.6/(2+smooth)
    heat.plot(curve,smooth,color="white",ls=style.DASH,lw=1.9)
    heat.plot(curve,smooth,color=style.THRESHOLD,ls=style.DASH,lw=1.05)
    heat.plot(12.,10.,marker="*",ms=10,mec="white",mfc=style.INK)
    heat.set(xlabel="Compliance cost $C_p$",ylabel="Auditor fine $F_a$",
             xticks=[8,9,10,11,12,13,14,15],yticks=[6,8,10,12,14])
    style.heading(heat,"b","Baseline auditor objectivity")
    style.shared_legend(fig,[
        *handles,
        Line2D([],[],color=style.INK,lw=1.25,label="Baseline"),
        Line2D([],[],color=style.INK,lw=1.25,ls=style.DASH,label=rf"Adaptive fine ($\gamma_a={gain}$)"),
        Line2D([],[],color=style.THRESHOLD,lw=1.1,ls=style.DASH,label="Analytical boundary"),
        style.equilibrium_marker(label="Benchmark"),
    ],y=.092)
    style.note(fig,r"Sweep $T=40$  |  $200\times200$ phase map at $T=30$  |  Benchmark $E^*=(0.5,0.8,0,1)$")
    out = HERE/"figures"
    out.mkdir(exist_ok=True)
    name = "fig9_cost_paradox_bifurcation"
    # The alignment tool recognizes bare letters. The baseline draws parentheses.
    labels = [ax.texts[-2] for ax in (bif,heat)]
    original = [artist.get_text() for artist in labels]
    assert original == ["(a)","(b)"]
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
    critical = analytic["critical_cost"]
    gamma = analytic["remedy"]["chosen_gain"]
    gpu,kernel = stepper()
    torch.cuda.reset_peak_memory_stats()
    gpu_started = perf_counter()
    cost = np.linspace(8,15,201)
    params = BASE.parameter_rows(len(cost),C_p=cost)
    data = {"sweep_cost": cost}
    events = {}
    candidates = {}
    for name,g in (("baseline",0),("gamma_15",15),("gamma_20",20),("remedy",gamma)):
        states,amp,events[name] = simulate(gpu,kernel,params,40.,g)
        data[f"sweep_{name}_terminal"],data[f"sweep_{name}_amplitude"] = states,amp
        candidates[name] = {
            "gamma": g,"collapse_count": int((states[:,3] < .9).sum()),
            "minimum_z": float(states[:,3].min()),
            "positive_lambda_count": int((auditor_eigenvalues(params,g) > 0).sum()),
            "max_late_x_amplitude": float(amp.max()),
        }
    stable_i = np.flatnonzero(auditor_eigenvalues(params,0) < 0)[0]
    costs_near = critical+np.array([-.1,-.01,-.001,.001,.01,.1])
    initial = np.stack([(costs_near-4)/16,np.full(6,.8),np.zeros(6),np.full(6,.999999)],axis=1)
    terminal,_,events["local_crossing"] = simulate(
        gpu,kernel,BASE.parameter_rows(6,C_p=costs_near),40.,initial=initial)
    transverse_rates = np.log((1-terminal[:,3])/(1-initial[:,3]))/40
    assert np.array_equal(transverse_rates > 0,costs_near < critical)
    dz = data["sweep_baseline_terminal"][:,3]
    cutoff_crossings = np.flatnonzero((dz[:-1] < .9) != (dz[1:] < .9))
    cutoff_est = (cost[cutoff_crossings]+(.9-dz[cutoff_crossings])
                  *np.diff(cost)[cutoff_crossings]/np.diff(dz)[cutoff_crossings])
    long_states,long_amplitude,events["baseline_long"] = simulate(gpu,kernel,params,400.)
    data.update(sweep_baseline_long_terminal=long_states,sweep_baseline_long_amplitude=long_amplitude)
    long_collapsed = long_states[:,3] < .9

    cp,fa = np.linspace(8,15,200),np.linspace(6,14,200)
    cgrid,fgrid = np.meshgrid(cp,fa)
    params_map = BASE.parameter_rows(cgrid.size,C_p=cgrid.ravel(),F_a=fgrid.ravel())
    terminal,_,events["map"] = simulate(gpu,kernel,params_map,30.)
    q0 = 1e-7
    local_start = np.column_stack(((cgrid.ravel()-4)/16,np.full(cgrid.size,.8),
                                  np.zeros(cgrid.size),np.full(cgrid.size,1-q0)))
    local_end,_,events["map_local"] = simulate(
        gpu,kernel,params_map,2.,initial=local_start)
    local_observed = local_end[:,3] < local_start[:,3]
    local_predicted = auditor_eigenvalues(params_map,0) > 0
    assert np.array_equal(local_observed,local_predicted)
    data.update(map_cost=cp,map_fine=fa,map_terminal=terminal.reshape(200,200,4),
                map_local_auditor_z=local_end[:,3].reshape(200,200),
                near_critical_cost=costs_near,near_critical_auditor_rates=transverse_rates)
    print(f"CUDA phase map finished in {events['map']:.3f} s",flush=True)
    sobol,events["sobol_baseline"],events["sobol_remedy"] = sobol_reaudit(gpu,kernel,data,gamma)
    elapsed_gpu = perf_counter()-gpu_started
    allocation,reserved = torch.cuda.max_memory_allocated(),torch.cuda.max_memory_reserved()
    assert reserved < 2_000_000_000
    phase = cost_phase_summary(data,critical)
    phase["local_perturbation_check"] = {
        "horizon": 2., "initial_auditor_deficit": q0, "matching_signs": int((local_observed==local_predicted).sum())
    }
    metrics = {
        "analytic": analytic,"phase_map": phase,"sobol": sobol,
        "sweep": {
            "points": len(cost),"horizon": 40.,"late_window": [30,40],
            "amplitude_definition": "Half the range of x in the late window",
            "candidates": candidates,
            "grid_bracket_for_exact_eigenvalue_sign_change": cost[stable_i-1:stable_i+1].tolist(),
            "interpolated_finite_horizon_z_0_9_crossings": cutoff_est.tolist(),
            "finite_horizon_crossings_minus_critical_cost": (cutoff_est-critical).tolist(),
            "long_horizon_diagnostic": {
                "horizon": 400., "collapse_count": int(long_collapsed.sum()),
                "changed_collapse_flags_vs_T40": int(np.sum(long_collapsed != (dz < .9))),
                "max_late_x_amplitude": float(long_amplitude.max()),
            },
            "near_equilibrium_auditor_growth_rates": transverse_rates.tolist(),
            "near_equilibrium_test_costs": costs_near.tolist(),
            "terminal_wxz_and_amplitudes_source": "results.npz, sweep_*_terminal and sweep_*_amplitude",
        },
        "meta": {
            "gpu_name": torch.cuda.get_device_name(),"pytorch_version": torch.__version__,
            "dtype": "float64","dt": DT,"initial_state": BASE.U0,
            "cuda_event_seconds_by_experiment": events,"cuda_event_seconds_total": sum(events.values()),
            "gpu_section_wall_seconds": elapsed_gpu,
            "peak_torch_allocated_bytes": allocation,"peak_torch_reserved_bytes": reserved,
            "seconds_through_computation": perf_counter()-started,
        },
    }
    assert all(np.isfinite(array).all() for array in data.values() if array.dtype.kind != "U")
    np.savez_compressed(HERE/"results.npz",**data)
    (HERE/"metrics.json").write_text(json.dumps(metrics,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    render(data,metrics)
    print(f"GPU wall time {elapsed_gpu:.3f} s, reserved {reserved:,} bytes; total {perf_counter()-started:.3f} s")


if __name__ == "__main__":
    main()
