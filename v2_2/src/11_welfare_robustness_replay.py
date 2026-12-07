"""GPU replay of Proposition 2 contrasts across welfare weights, discounts, and cost shapes."""
import ctypes as ct, importlib.util, json
from pathlib import Path
import numpy as np
import torch
from module3_welfare_replay import CONTRASTS, load_kernel as _unused, paired  # noqa: F401

HERE = Path(__file__).resolve().parent
OUT_JSON = HERE.parent / "outputs" / "welfare_robustness.json"
OUT_TEX = HERE.parent / "outputs" / "tables" / "table_welfare_robustness.tex"


def build_source():
    src = (HERE / "t2_closedloop.cu").read_text(encoding="utf-8").split('extern "C" __global__ void hopf(')[0]
    edits = {
        "int steps, int pilot, int methods)": "int steps, int pilot, int methods, int selection)",
        "int path = id % paths, method = id / paths;": """int path = id % paths, method = id / paths;
    for (int m=0, pos=-1; m<11; ++m) {
        pos += (selection >> m) & 1;
        if (((selection >> m) & 1) && pos == method) { method=m; break; }
    }
    double qu=0., qoth=0., qlin=0., qquad=0., qcub=0., qasym=0.;
    double j01=0., j15=0., j30=0., exp01=0., exp15=0., exp30=0.;
    double i01=1., i15=1., i30=1.;
    const double d01=exp(-.01*stride*.00625), d15=exp(-.15*stride*.00625), d30=exp(-.30*stride*.00625);""",
        "expected+=interval*instant_discount*cfg->c_xi*cost;": """expected+=interval*instant_discount*cfg->c_xi*cost;
            exp01+=interval*i01*cfg->c_xi*cost; exp15+=interval*i15*cfg->c_xi*cost; exp30+=interval*i30*cfg->c_xi*cost;""",
        "instant_discount*=discount;": """const double w0=.5*dt*instant_discount, w1=w0*discount;
        const double fr0=false_rate*x, fr1=false_rate*xn;
        const double f0_=fine, f1_=fn, ex0=fmax(0.,f0_-cfg->f0), ex1=fmax(0.,f1_-cfg->f0);
        qu += w0*u + w1*un;
        qoth += w0*(cfg->cw*x+cfg->cg+cfg->sa*(1.-h)) + w1*(cfg->cw*xn+cfg->cg+cfg->sa*(1.-hn));
        qlin += w0*fr0*(.375*f0_) + w1*fr1*(.375*f1_);
        qquad += w0*fr0*(square(f0_)/8.) + w1*fr1*(square(f1_)/8.);
        qcub += w0*fr0*(f0_*f0_*f0_/24.) + w1*fr1*(f1_*f1_*f1_/24.);
        qasym += w0*fr0*(.5*square(f0_)/8.+1.5*square(ex0)/8.) + w1*fr1*(.5*square(f1_)/8.+1.5*square(ex1)/8.);
        j01 -= .5*dt*i01*(loss+d01*loss_next); j15 -= .5*dt*i15*(loss+d15*loss_next); j30 -= .5*dt*i30*(loss+d30*loss_next);
        i01*=d01; i15*=d15; i30*=d30;
        instant_discount*=discount;""",
        "for (int k=0; k<15; ++k) output[id*15+k]=row[k];": """for (int k=0; k<15; ++k) output[id*24+k]=row[k];
    const double extra[9]={qu,qoth+expected,qlin,qquad,qcub,qasym,j01-exp01,j15-exp15,j30-exp30};
    for (int k=0; k<9; ++k) output[id*24+15+k]=extra[k];""",
    }
    for old, new in edits.items():
        assert src.count(old) == 1, old
        src = src.replace(old, new)
    return src.encode("ascii")


def compile_runner():
    torch.cuda.init()
    torch.empty(1, device="cuda")
    rtc = ct.CDLL(str(Path(torch.__file__).parent / "lib" / "nvrtc64_120_0.dll"))
    drv = ct.WinDLL("nvcuda.dll")
    prog = ct.c_void_p()
    assert rtc.nvrtcCreateProgram(ct.byref(prog), build_source(), b"robust.cu", 0, None, None) == 0
    major, minor = torch.cuda.get_device_capability()
    opts = (ct.c_char_p * 3)(f"--gpu-architecture=compute_{major}{minor}".encode(), b"--std=c++17", b"--fmad=false")
    if rtc.nvrtcCompileProgram(prog, len(opts), opts):
        sz_l = ct.c_size_t()
        rtc.nvrtcGetProgramLogSize(prog, ct.byref(sz_l))
        log = ct.create_string_buffer(sz_l.value)
        rtc.nvrtcGetProgramLog(prog, log)
        raise RuntimeError(log.value.decode())
    sz = ct.c_size_t()
    rtc.nvrtcGetPTXSize(prog, ct.byref(sz))
    ptx = ct.create_string_buffer(sz.value)
    rtc.nvrtcGetPTX(prog, ptx)
    rtc.nvrtcDestroyProgram(ct.byref(prog))
    mod, fn = ct.c_void_p(), ct.c_void_p()
    drv.cuModuleLoadData(ct.byref(mod), ptx)
    drv.cuModuleGetFunction(ct.byref(fn), mod, b"benchmark")
    def run(noise, initial, config, methods):
        steps, _, paths = noise.shape
        out = torch.empty((len(methods), paths, 24), dtype=torch.float64, device="cuda")
        mask = sum(1 << m for m in methods)
        args = [ct.c_void_p(x.data_ptr()) for x in (noise, initial, config, out)]
        args.extend(ct.c_int(x) for x in (paths, 1, 16, steps, 0, len(methods), mask))
        ptrs = (ct.c_void_p * len(args))(*(ct.addressof(x) for x in args))
        drv.cuLaunchKernel(fn, (paths * len(methods) + 127) // 128, 1, 1, 128, 1, 1, 0,
                           ct.c_void_p(torch.cuda.current_stream().cuda_stream), ptrs, None)
        return out.cpu().numpy()
    return run


def eval_welfare_variants(ext, mu_fp_base):
    qu, qoth, qlin, qquad, qcub, qasym, j01, j15, j30 = [ext[:, i] for i in range(9)]
    j_base = -(2.6 * qu + mu_fp_base * qquad + qoth)
    variants = {"baseline (lambda_w=2.60, 1.0x mu_fp, r=0.06, quad)": j_base}
    for lw in (0.65, 1.30, 5.20):
        variants[f"lambda_w={lw:.2f}"] = -(lw * qu + mu_fp_base * qquad + qoth)
    for sc in (0.5, 2.0, 4.0):
        variants[f"mu_fp={sc:.1f}x"] = -(2.6 * qu + (sc * mu_fp_base) * qquad + qoth)
    for r_lbl, j_arr in (("r=0.01", j01), ("r=0.15", j15), ("r=0.30", j30)):
        variants[r_lbl] = j_arr
    variants["cost=linear (3F/8)"] = -(2.6 * qu + mu_fp_base * qlin + qoth)
    variants["cost=cubic (F^3/24)"] = -(2.6 * qu + mu_fp_base * qcub + qoth)
    variants["cost=asymmetric"] = -(2.6 * qu + mu_fp_base * qasym + qoth)
    return variants


def main():
    spec = importlib.util.spec_from_file_location("r2", HERE / "02_t2_gpu_empirical_closedloop.py")
    r2 = importlib.util.module_from_spec(spec); spec.loader.exec_module(r2)
    gpu = json.loads((HERE.parent / "outputs" / "t2_gpu_closedloop_results.json").read_text(encoding="utf-8"))
    arch = np.load(HERE.parent / "outputs" / "t2_gpu_closedloop_arrays.npz")
    run = compile_runner()
    noise = r2.normal(2560, gpu["paths"], 42, dims=2)
    all_methods = r2.METHODS + r2.REFERENCES

    # Collect outputs for all non-indifference cells
    cell_data = {}
    max_res = 0.0
    for key, case in gpu["benchmark"].items():
        if case["regime"] == "indifference":
            continue
        sel = {"HT", "Adaptive_Xi"}
        for _, ck, m1, m2 in CONTRASTS:
            if ck == key:
                sel.update((m1, m2))
        indices = [i for i, m in enumerate(case["methods"]) if m in sel]
        params = case["parameters"]
        rates = [params["rate"].get(m, params["w"] * params["xi"]) for m in all_methods]
        cfg = r2.tensor([params[k] for k in r2.BENCH_CONFIG] + rates)
        x0 = r2.tensor(arch["benchmark__initial_x_" + case["regime"]])
        vals = run(noise[:round(case["horizon"] / 0.00625)], x0, cfg, indices)
        old = arch["benchmark__" + key][-1, indices]
        np.testing.assert_allclose(vals[:, :, :15], old, atol=3e-11, rtol=0)
        for m_idx, m in enumerate([case["methods"][i] for i in indices]):
            v = eval_welfare_variants(vals[m_idx, :, 15:], params["mu_fp"])
            res = float(np.max(np.abs(v["baseline (lambda_w=2.60, 1.0x mu_fp, r=0.06, quad)"] - old[m_idx, :, 5])))
            max_res = max(max_res, res)
            cell_data.setdefault(key, {})[m] = v
    assert max_res < 1e-11, f"Baseline welfare mismatch: {max_res}"

    # Evaluate contrasts + all 12 empirical Adaptive_Xi vs HT
    key_contrasts = [
        ("FFT EB vs HT", "fixed_honesty__fft__composite__severe", "Empirical_Bayes_Shrink", "HT"),
        ("CNN EB vs HT", "fixed_honesty__cnn__composite__severe", "Empirical_Bayes_Shrink", "HT"),
        ("FFT Kalman vs EMA", "fixed_honesty__fft__composite__severe", "Adaptive_Kalman", "EMA_fixed"),
        ("FFT Adaptive_Xi vs HT", "fixed_honesty__fft__composite__severe", "Adaptive_Xi", "HT"),
        ("Prop2 mod. Xi vs HT", "t2_moderate_xi_0.40", "Adaptive_Xi", "HT"),
    ]
    vnames = list(next(iter(next(iter(cell_data.values())).values())).keys())
    summary = {}
    for vn in vnames:
        c_res = {lbl: paired(cell_data[ck][m1][vn] - cell_data[ck][m2][vn]) for lbl, ck, m1, m2 in key_contrasts}
        emp_wins = sum(paired(cell_data[k]["Adaptive_Xi"][vn] - cell_data[k]["HT"][vn])["ci95"][0] > 0
                       for k in cell_data if "honesty" in k)
        summary[vn] = dict(contrasts=c_res, adaptive_xi_12cell_wins=emp_wins)

    OUT_JSON.write_text(json.dumps(dict(max_baseline_residual=max_res, variants=summary), indent=2), encoding="utf-8")
    # Write concise LaTeX table
    lines = [
        "\\begin{table}[tbp]", "\\centering",
        "\\caption{Welfare-specification sensitivity of paired closed-loop contrasts ($\\Delta t=0.00625$, $5{,}000$ CRN paths).}",
        "\\label{tab:welfare-robustness}", "\\footnotesize", "\\setlength{\\tabcolsep}{3.5pt}",
        "\\begin{tabular}{@{}lcccc@{}}", "\\toprule",
        "Welfare specification & FFT EB vs.\\ HT & CNN EB vs.\\ HT & FFT Kal.\\ vs.\\ EMA & Adap.\\ Review ($12/12$) \\\\",
        "\\midrule",
    ]
    for vn in vnames:
        c = summary[vn]["contrasts"]
        def fmt(d):
            return f"{d['mean']:+.3f} [{d['ci95'][0]:+.3f},{d['ci95'][1]:+.3f}]"
        wins = summary[vn]["adaptive_xi_12cell_wins"]
        lbl = vn.replace("_", "\\_")
        lines.append(f"{lbl} & {fmt(c['FFT EB vs HT'])} & {fmt(c['CNN EB vs HT'])} & "
                     f"{fmt(c['FFT Kalman vs EMA'])} & {wins}/12 ($\\mathrm{{CI}}_L>0$) \\\\")
    lines.extend(["\\bottomrule", "\\end{tabular}", "\\end{table}"])
    OUT_TEX.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("max_res:", max_res)
    for vn in vnames:
        c = summary[vn]["contrasts"]
        print(f"{vn:36s} | FFT_EB={c['FFT EB vs HT']['mean']:+.4f} | CNN_EB={c['CNN EB vs HT']['mean']:+.4f} | "
              f"Kal={c['FFT Kalman vs EMA']['mean']:+.4f} | Wins={summary[vn]['adaptive_xi_12cell_wins']}/12")


if __name__ == "__main__":
    main()
