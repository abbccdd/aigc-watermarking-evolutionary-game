"""Run FP64, nested-CRN logit-SDE experiments on the local CUDA device."""
import argparse
import ctypes as ct
import hashlib
import json
import time
from pathlib import Path
from threading import Event, Thread

import numpy as np
import torch
from scipy.linalg import eig
from scipy.stats import t as student
import sympy as sp

from t2_theory import (FROZEN_T2, LEDGER_KEYS, OUT, filter_ledger_calibration, ledger_cuda_source,
                       ledger_matrix, load_inputs, mix_rates, truth_components, write_json)


METHODS = ['HT', 'TwoPhase_Hajek', 'WOR_Stratified', 'EMA_fixed',
           'Adaptive_Kalman', 'Adaptive_Xi', 'Empirical_Bayes_Shrink', 'RTruth_Neyman', 'Fixed_Shrink_35']
FIELDS = ['mse_pre', 'mse_post', 'mse_controller', 'clip_rate', 'controller_clip_rate',
          'J', 'terminal_compliance', 'expected_review_cost', 'realized_review_cost',
          'mean_xi0', 'mean_gain_or_shrinkage', 'M0_rate', 'terminal_honesty',
          'fine_saturation_rate', 'false_penalty_loss']
REFERENCES = ['Report_reference', 'Oracle_truth_reference']
BENCH_CONFIG = (
    'alpha beta eta xi f0 gain mu_fp sx sz c_xi truth_price x_ref cw cg sa fine_max w e z0 '
    'proposition2 truth_ratio wor_high wor_mix').split()
STRIDES = (4, 2, 1)
NAMES = ('kgw__paraphrase', 'fft__composite', 'cnn__composite')
DEVICE = torch.device('cuda')


class Kernels:
    def __init__(self):
        torch.cuda.init()
        context_tensor = torch.empty(1, device=DEVICE)
        library = Path(torch.__file__).parent / 'lib/nvrtc64_120_0.dll'
        rtc = ct.CDLL(str(library))
        driver = ct.WinDLL('nvcuda.dll')
        source = ledger_cuda_source().encode() + Path(__file__).with_name('t2_closedloop.cu').read_bytes()
        program = ct.c_void_p()
        self.check(rtc.nvrtcCreateProgram(ct.byref(program), source, b't2.cu', 0, None, None))
        try:
            arch = torch.cuda.get_device_capability()
            options = (ct.c_char_p * 3)(f'--gpu-architecture=compute_{arch[0]}{arch[1]}'.encode(),
                                        b'--std=c++17', b'--fmad=false')
            rc = rtc.nvrtcCompileProgram(program, len(options), options)
            if rc:
                size = ct.c_size_t()
                self.check(rtc.nvrtcGetProgramLogSize(program, ct.byref(size)))
                log = ct.create_string_buffer(size.value)
                self.check(rtc.nvrtcGetProgramLog(program, log))
                raise RuntimeError(log.value.decode())
            size = ct.c_size_t()
            self.check(rtc.nvrtcGetPTXSize(program, ct.byref(size)))
            ptx = ct.create_string_buffer(size.value)
            self.check(rtc.nvrtcGetPTX(program, ptx))
        finally:
            self.check(rtc.nvrtcDestroyProgram(ct.byref(program)))
        self.module = ct.c_void_p()
        self.driver = driver
        self.check(driver.cuModuleLoadData(ct.byref(self.module), ptx))
        self.functions = {}
        for name in ('benchmark', 'hopf', 'hopf_ledger'):
            fn = ct.c_void_p()
            self.check(driver.cuModuleGetFunction(ct.byref(fn), self.module, name.encode()))
            self.functions[name] = fn

    @staticmethod
    def check(status):
        if status:
            raise RuntimeError(f'CUDA/NVRTC status {status}')

    def run(self, name, count, *args):
        vals = [ct.c_void_p(a.data_ptr()) if torch.is_tensor(a) else ct.c_int(a) for a in args]
        ptrs = (ct.c_void_p * len(vals))(*(ct.addressof(a) for a in vals))
        stream = ct.c_void_p(torch.cuda.current_stream().cuda_stream)
        self.check(self.driver.cuLaunchKernel(self.functions[name], (count+127)//128, 1, 1,
                                             128, 1, 1, 0, stream, ptrs, None))


def normal(steps, paths, seed, dims=1):
    gen = torch.Generator(device=DEVICE).manual_seed(seed)
    return torch.randn((steps, dims, paths), device=DEVICE, dtype=torch.float64,
                       generator=gen).mul_(np.sqrt(.00625))


def tensor(value):
    return torch.as_tensor(value, dtype=torch.float64, device=DEVICE)


def bench(kernel, noise, initial, config, stride, pilot, n_methods):
    paths = noise.shape[-1]
    out = torch.empty((n_methods, paths, len(FIELDS)), dtype=torch.float64, device=DEVICE)
    kernel.run('benchmark', paths*n_methods, noise, initial, tensor(config), out, paths, stride, 16//stride,
               noise.shape[0]//stride, pilot, n_methods)
    return out.cpu().numpy()


def interval(values):
    mean = float(values.mean())
    half = float(student.ppf(.975, len(values)-1)*values.std(ddof=1)/np.sqrt(len(values)))
    return {'mean': mean, 'ci95': [mean-half, mean+half]}


def initials(paths, seed, proposition2):
    rng = np.random.default_rng(seed)
    if proposition2:
        return rng.uniform(.22,.28,paths)
    x0 = np.resize(np.array([.15,.40,.65]),paths)
    rng.shuffle(x0)
    return x0


def benchmark_cases(scores, roc, bridge):
    b = bridge['parameters']
    x_ref = b['x_target'] if 'x_target' in b else b['xref']
    assert x_ref==.70
    base = dict(eta=b['eta'],sx=.08,c_xi=b['c_xi'],truth_price=2.,x_ref=x_ref,cw=b['Cw'],
                cg=b['Cg'],sa=b['Sa'],w=b['w'],e=b['e'],proposition2=0.)
    cases = {}
    for detector in NAMES:
        for mode in ('moderate','severe'):
            key = f'{detector}__{mode}'
            # Frozen social KGW moderate has xi=.001, below the minimum WOR design.
            policy_mode = 'moderate_variance' if key=='kgw__paraphrase__moderate' else mode
            entry = bridge['optimization_cases'][key]
            policy = bridge['optimization_cases'][f'{detector}__{policy_mode}']['social']
            scenario = entry['scenario']
            a,beta,_,fpr = mix_rates(scores,detector,policy['threshold'],scenario['gamma'])
            np.testing.assert_allclose([a,beta],[policy['alpha'],policy['beta']],atol=2e-12,rtol=0)
            metadata = dict(roc_case=key, threshold=policy['threshold'],policy_source=policy_mode,
                            gamma=scenario['gamma'],h=scenario['h'],attacked_fpr_sensitivity=fpr,
                            xi_e2_bridge=policy['xi_e2'],
                            roc_attacked_operating_point=roc['comparators'][detector.split('__')[0]][
                                detector.split('__')[1]]['at_fpr_le_1pct'])
            for regime,sz in (('fixed_honesty',0.),('evolving_honesty',.10)):
                cfg = dict(base, alpha=a,beta=beta,z0=1.-scenario['h'],xi=policy['xi'],f0=policy['F0'],
                           gain=policy['k'],mu_fp=scenario['mu_fp'],sz=sz,fine_max=min(b['Fmax'],b['Lfp']/beta))
                cases[f'{regime}__{key}'] = (cfg,dict(metadata,regime=regime,horizon=12.))
    frozen = json.loads(FROZEN_T2.read_text(encoding='utf-8'))['T2']
    spec = frozen['parameters']
    for regime, values in (('moderate',(.40,)),('high',(.55,.70))):
        original = frozen['scenarios'][regime]
        for xi in values:
            row = next(row for row in original['rows'] if row['xi']==xi)
            assert row['e2_initial_feasible']
            cfg = dict(base,alpha=spec['alpha'],beta=spec['beta'],eta=spec['eta'],w=spec['w'],
                       e=spec['rho']+(1-spec['rho'])*spec['w'],sz=spec['sigma_z'],xi=xi,z0=original['z0'],
                       f0=spec['F0'],gain=spec['k'],mu_fp=.65,x_ref=.60,
                       c_xi=spec['c_per_review']*spec['batch_items'],fine_max=spec['Fmax'],proposition2=1.)
            cases[f't2_{regime}_xi_{xi:.2f}'] = (cfg,dict(regime='proposition2',horizon=spec['T'],
                frozen_reference=row, xi_e2_bridge=original['xi_e2'], xi_variance_threshold=original['xi_dyn']))
    cfg = dict(next(iter(cases.values()))[0],eta=0.,z0=.5,xi=.35,gain=0.,sz=0.)
    cases['adaptive_indifference'] = (cfg,dict(regime='indifference',horizon=12.))
    return cases


def calibrated_config(kernel, pilot, x0, values):
    p_ht = values['w']*values['xi']
    _, _, var0, var1 = truth_components(.75,values['eta']*(1-values['z0']),values['alpha'],values['beta'])
    values = dict(values,truth_ratio=np.sqrt(var1/var0),wor_mix=0.,wor_high=p_ht)
    n_params = len(BENCH_CONFIG)
    cfg = np.r_[[values[key] for key in BENCH_CONFIG],np.full(11,p_ht)]
    selected = np.arange(1,len(METHODS))
    indices = n_params+selected
    target = bench(kernel,pilot,x0,cfg,1,1,1)[0,:,7].mean()
    lo = np.full(len(selected),.0001)
    hi = np.ones(len(selected))
    hi[[4,6]] = [5.,max(2.,2./cfg[n_params-3])]
    for _ in range(18):
        cfg[indices] = (lo+hi)/2
        costs = bench(kernel,pilot,x0,cfg,1,1,len(METHODS))[selected,:,7].mean(axis=1)
        lo = np.where(costs<target,cfg[indices],lo)
        hi = np.where(costs>=target,cfg[indices],hi)
    cfg[indices] = (lo+hi)/2
    cfg[n_params+2],cfg[n_params-2] = lo[1],hi[1]
    a,b = 0.,1.
    best_weight,best_error = 0.,np.inf
    for weight in [0.,1.,*([None]*12)]:
        cfg[n_params-1] = (a+b)/2 if weight is None else weight
        cost = bench(kernel,pilot,x0,cfg,1,1,3)[2,:,7].mean()
        error = abs(cost-target)
        if error<best_error:
            best_weight,best_error = cfg[n_params-1],error
        if weight is None:
            if cost<target:
                a = cfg[n_params-1]
            else:
                b = cfg[n_params-1]
    cfg[n_params-1] = best_weight
    costs = bench(kernel,pilot,x0,cfg,1,1,len(METHODS))[:,:,7].mean(axis=1)
    return cfg, float(target), dict(zip(METHODS,np.abs(costs-target).tolist()))


def benchmark(kernel, scores, roc, bridge, count, pilot_count):
    arrays, scenarios = {}, {}
    noise = normal(2560,count,42,dims=2)
    pilot = normal(2560,pilot_count,43,dims=2)
    for key,(values,meta) in benchmark_cases(scores,roc,bridge).items():
        proposition2 = bool(values['proposition2'])
        steps = int(meta['horizon']/.00625)
        x0 = initials(count,42,proposition2)
        xp = initials(pilot_count,43,proposition2)
        config,target,pilot_gaps = calibrated_config(kernel,pilot[:steps],tensor(xp),values)
        methods = METHODS+REFERENCES if proposition2 else METHODS
        device_x0 = tensor(x0)
        results = np.stack([bench(kernel,noise[:steps],device_x0,config,stride,0,len(methods))
                            for stride in STRIDES])
        if not np.isfinite(results).all():
            raise RuntimeError(f'Nonfinite benchmark {key}')
        arrays['benchmark__'+key] = results
        arrays['benchmark__initial_x_'+meta['regime']] = x0
        policy_values = dict(zip(BENCH_CONFIG,config[:len(BENCH_CONFIG)].tolist()))
        policy_values['rate'] = dict(zip(methods,config[len(BENCH_CONFIG):].tolist()))
        steps_summary = {}
        for j,(stride,data) in enumerate(zip(STRIDES,results)):
            steps_summary[str(stride*.00625)] = {
                name: {**dict(zip(FIELDS, row.mean(axis=0).tolist())),
                       'paired_J_minus_HT': interval(row[:,5]-data[0,:,5]),
                       'paired_review_cost_minus_HT': interval(row[:,7]-data[0,:,7]),
                       'paired_J_minus_next_finer': interval(row[:,5]-results[j+1,i,:,5]) if j<2 else None}
                for i,(name,row) in enumerate(zip(methods,data))}
        if key=='adaptive_indifference':
            np.testing.assert_array_equal(results[:,5,:,6],results[:,0,:,6])
        scenarios[key] = dict(meta, methods=methods,parameters=policy_values,pilot_target_cost=target,
                              pilot_absolute_cost_gap=pilot_gaps, steps=steps_summary)
        print(f'Benchmark {key} completed (pilot max gap {max(pilot_gaps.values()):.2e})',flush=True)
    return scenarios, arrays


def hopf_controls(w, gain, tau, shrink):
    a, b, h, x, z, xi = (w[k] for k in ('alpha','beta','h','x','z','xi'))
    B = x*(1-x)*w['F0']*a*(1-xi)
    C = z*(1-z)*w['a1']
    G = x*(1-x)*w['delta']*gain
    D = -(1-shrink)+shrink*(h*a-(a-b))
    E = shrink*a*(1-x)
    return B, C, G, D, E


def jacobian(B, C, G, D, E, tau):
    if tau == 0.:
        return np.array([[G*D, B+G*E],[C,0.]])
    return np.array([[0., B,G], [C,0.,0.], [D/tau,E/tau,-1./tau]])


def hopf_coefficient(witness, gain, tau, lam):
    """First Lyapunov coefficient of the unsaturated local deterministic drift."""
    x,z,y = coords = sp.symbols('x z y', real=True)
    a,b,h,xi = [witness[k] for k in ('alpha','beta','h','xi')]
    F0 = witness['F0']
    d = a*(1-(1-z)*(1-xi))-b
    pR = b+(a-b-a*(1-z))*(1-x)
    pR0 = b+(a-b-a*h)*.5
    local = [(1-x)*x*(d*(F0+gain*y)-witness['delta']*F0),
             z*(1-z)*witness['a1']*(x-.5),
             ((1-lam)*(.5-x)+lam*(pR-pR0)-y)/tau]
    at = {x:.5,z:1-h,y:0.}
    dd = lambda f,*v: float(sp.diff(f,*v).subs(at))
    m = np.array([[dd(f,i) for i in coords] for f in local])
    B = np.array([[[dd(f,i,j) for j in coords] for i in coords] for f in local])
    C = np.array([[[[dd(f,i,j,k) for k in coords] for j in coords] for i in coords] for f in local])
    values,left,right = eig(m,left=True,right=True)
    i = values.imag.argmax()
    w = values[i].imag
    q = right[:,i]
    p = left[:,i]/np.vdot(left[:,i],q).conjugate()
    b2 = lambda u,v: np.einsum('ijk,j,k->i',B,u,v)
    qc = q.conjugate()
    cubic = np.einsum('ijkl,j,k,l->i',C,q,q,qc)
    g21 = cubic-2*b2(q,np.linalg.solve(m,b2(q,qc)))+b2(qc,np.linalg.solve(2j*w*np.eye(3)-m,b2(q,q)))
    dmt = m.copy()*0
    dmt[-1] = -m[-1]/tau
    return dict(frequency=float(w), jacobian_crossing_real=float(values[i].real),
                transversality=float(np.vdot(p,dmt@q).real),
                first_lyapunov=float(np.vdot(p,g21).real/(2*w)))


def hopf_scan(kernel, bridge, count):
    arrays, reports = {}, {}
    fine_steps = 57600
    output_clock = 160
    for detector in NAMES:
        witness = bridge['scans'][detector]['witnesses'][0]
        params = witness.copy()
        B,C,G,D,E = hopf_controls(params, params['k'], 0., 0.)
        np.testing.assert_allclose(jacobian(B,C,G,D,E,0.), params['J_truth'], atol=2e-14)
        B,C,G,D,E = hopf_controls(params, params['k'], 0., 1.)
        np.testing.assert_allclose(jacobian(B,C,G,D,E,0.), params['J_report'], atol=2e-14)
        threshold = 1./(1.+params['h']*params['alpha']-(params['alpha']-params['beta']))
        lam = .96*threshold
        B,C,G,D,E = hopf_controls(params, params['k'], 0., lam)
        tau_critical = D/(C*E)
        gains = np.linspace(.25, 8., 60)
        taus = tau_critical*np.linspace(.1, 3., 80)
        abscissa = np.array([[np.linalg.eigvals(jacobian(*hopf_controls(params, g, t, lam),t)).real.max()
                              for g in gains] for t in taus])
        conditions = [(g, ratio*tau_critical, lam) for g in (2., 4., 8.)
                      for ratio in (.25, .7, 1., 1.6, 3.)]
        conditions += [(4.,0.,s) for s in (.8*threshold, 1.05*threshold, 1.)]
        conditions += [(4.,3*tau_critical,0.)]
        actual = [np.linalg.eigvals(jacobian(*hopf_controls(params,g,t,s),t)) for g,t,s in conditions]
        # Plus/minus the same deterministic perturbation under the same Brownian path.
        configs = [[params['alpha'],params['beta'],params['h'],params['xi'],g,t,s,.005,
                    params['a1'],params['F0'],eps] for g,t,s in conditions for eps in (.04,-.04)]
        device_cfg = tensor(configs)
        records = fine_steps//output_clock+1
        shape = (len(conditions), count, records)
        responses = np.empty((3, *shape))
        for start in range(0, count, 160):
            n = min(160, count-start)
            noise = normal(fine_steps, n, 42+start, dims=2)
            for j, stride in enumerate(STRIDES):
                out = torch.empty((len(configs), n, records), dtype=torch.float64, device=DEVICE)
                kernel.run('hopf', len(configs)*n, noise, device_cfg, out, n, stride,
                           fine_steps//stride, len(configs), output_clock//stride, records)
                response = out.cpu().numpy().reshape(len(conditions),2,n,records)
                responses[j,:,start:start+n] = (response[:,0]-response[:,1])/2
                del out
            del noise
        if not np.isfinite(responses).all():
            raise RuntimeError(f'Nonfinite Hopf responses {detector}')
        arrays['hopf_response__'+detector] = responses.mean(axis=2)
        arrays['hopf_surface__'+detector] = abscissa
        arrays['hopf_gains__'+detector] = gains
        arrays['hopf_taus__'+detector] = taus
        arrays['hopf_t__'+detector] = np.arange(records)*output_clock*.00625
        metrics = []
        for c_idx, (g,t,s) in enumerate(conditions):
            series = responses[:,c_idx]
            rms = np.sqrt(np.square(series[:,:,records//2:]).mean(axis=-1))
            peak = np.abs(series).max(axis=-1)
            metrics.append({'k':g,'tau':t,'shrink':s,'abscissa':float(actual[c_idx].real.max()),
                            'imag_max':float(np.abs(actual[c_idx].imag).max()),
                            'late_rms': [interval(r) for r in rms],
                            'peak_abs': [interval(r) for r in peak],
                            'late_rms_coarse_minus_fine':interval(rms[0]-rms[2])})
        reports[detector] = {'witness': params, 'lambda_crit': threshold, 'lambda_scan': lam,
                             'tau_crit': tau_critical, 'conditions': metrics,
                             'nonlinear_hopf': {str(g):hopf_coefficient(params,g,tau_critical,lam)
                                                for g in (2.,4.,8.)}}
        print(f'Hopf scan {detector} completed', flush=True)
    return reports, arrays


def ledger_scan(kernel, theory, count):
    profiles = filter_ledger_calibration()
    reports, arrays = {}, {}
    steps, sample, sigma = 38400, 80, .005
    records = steps//sample+1
    arrays['ledger_time'] = np.arange(records)*sample*.00625
    for name in ('endogenous_w','w_equals_1'):
        p = profiles[name]
        report = theory['profiles'][name]
        cells, configs = [], []
        fine_cap = min(6.,1.35/(p['params']['b']*(p['params']['rho']+(1-p['params']['rho'])*p['state'][0])))
        for gain in (2,4,8):
            roots = report['biased'][str(gain)]['positive_roots']
            critical = next(row['tau'] for row in roots if row['qualified'] and row['transversality']>0)
            for shrink in (report['lambda_scan'],0.):
                for ratio in (.25,.70,1.,1.60,3.):
                    tau = ratio*critical
                    eigen = np.linalg.eigvals(ledger_matrix(p,gain,tau,shrink))
                    cells.append(dict(k=gain,tau=tau,ratio=ratio,tau_crit=critical,shrink=shrink,
                                      abscissa=float(eigen.real.max())))
                    configs.extend([*p['state'],p['report_ref'],gain,tau,shrink,sigma,eps,fine_cap]
                                   for eps in (.04,-.04))
        device_cfg = tensor(configs)
        params = tensor([p['params'][key] for key in LEDGER_KEYS])
        totals = np.zeros((len(cells),records,3))
        rms = np.empty((len(cells),count,3))
        for start in range(0,count,160):
            n = min(160,count-start)
            noise = normal(steps,n,42+start,dims=3)
            out = torch.empty((len(configs),n,records,3),device=DEVICE,dtype=torch.float64)
            kernel.run('hopf_ledger',len(configs)*n,noise,params,device_cfg,out,n,steps,len(configs),sample,records)
            paired = out.cpu().numpy().reshape(len(cells),2,n,records,3)
            half_gap = (paired[:,0]-paired[:,1])/2
            if not np.isfinite(half_gap).all():
                raise RuntimeError(f'Nonfinite ledger scan {name}')
            totals += half_gap.sum(axis=1)
            rms[:,start:start+n] = np.sqrt(np.square(half_gap[:,:,records//2:]).mean(axis=2))
            del noise,out
        labels = ('x','w','z')
        for cell, row in zip(cells,rms):
            cell['late_rms'] = {label:interval(values) for label,values in zip(labels,row.T)}
        reports[name] = dict(conditions=cells, sigma=sigma, dt=.00625,horizon=steps*.00625,
                             initial_perturbation_logit_x=.04, monitored_states=labels)
        arrays['ledger_response__'+name] = totals/count
        arrays['ledger_rms__'+name] = rms
        print(f'Ledger scan {name} completed',flush=True)
    return reports, arrays


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--paths', type=int, default=5000)
    parser.add_argument('--pilot-paths', type=int, default=5000)
    parser.add_argument('--part', choices=('all','benchmark','hopf','ledger'), default='all')
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    if args.paths != 5000 and not args.smoke:
        parser.error('The delivery requires 5,000 paths per cell')
    start = time.perf_counter()
    np.random.seed(42)
    torch.manual_seed(42)
    scores, roc, bridge, hashes = load_inputs()
    hashes[FROZEN_T2.name] = hashlib.sha256(FROZEN_T2.read_bytes()).hexdigest()
    theory = json.loads((OUT/'t2_theory_results.json').read_text(encoding='utf-8'))
    kernels = Kernels()
    torch.cuda.reset_peak_memory_stats()
    sections, arrays = {}, {}
    stop = Event()
    device_memory = []
    def sample_memory():
        while not stop.is_set():
            free,total = torch.cuda.mem_get_info(0)
            device_memory.append(total-free)
            stop.wait(.05)
    observer = Thread(target=sample_memory,daemon=True)
    observer.start()
    try:
        for name, runner in [('benchmark', lambda: benchmark(kernels,scores,roc,bridge,args.paths,args.pilot_paths)),
                             ('hopf', lambda: hopf_scan(kernels,bridge,args.paths)),
                             ('ledger', lambda: ledger_scan(kernels,theory['endogenous_filter'],args.paths))]:
            if args.part in ('all', name):
                section_start = time.perf_counter()
                sections[name], data = runner()
                arrays.update(data)
                sections[name+'_seconds'] = time.perf_counter()-section_start
                torch.cuda.empty_cache()
        torch.cuda.synchronize()
    finally:
        stop.set()
        observer.join()
    reserved = torch.cuda.max_memory_reserved()
    device_peak = max(device_memory)
    if max(reserved,device_peak) >= 2_000_000_000:
        raise RuntimeError(f'GPU memory bound exceeded: allocator={reserved}, total sampled={device_peak}')
    results = dict(gpu=torch.cuda.get_device_name(), torch=torch.__version__, dtype='float64',
                   paths=args.paths, pilot_paths=args.pilot_paths, seed=42, methods=METHODS,
                   fields=FIELDS, dt=[s*.00625 for s in STRIDES], review_interval=.1,
                   peak_allocated_bytes=torch.cuda.max_memory_allocated(), peak_reserved_bytes=reserved,
                   sampled_device_peak_bytes=device_peak, memory_sampling_period_seconds=.05,
                   wall_seconds=time.perf_counter()-start, inputs=hashes, **sections)
    if args.smoke:
        print({k:v for k,v in results.items() if k not in ('benchmark','hopf','ledger')})
        return
    if args.part != 'all':
        raise RuntimeError('Delivery bundles require both simulation sections')
    # Curves are generated by the exact acquisition calculation invoked in the same run.
    from t2_theory import empirical_acquisition
    results['empirical_acquisition'], budget_arrays = empirical_acquisition(scores, roc, bridge)
    arrays.update(budget_arrays)
    np.savez_compressed(OUT/'t2_gpu_closedloop_arrays.npz', **arrays)
    results['wall_seconds'] = time.perf_counter()-start
    write_json(OUT/'t2_gpu_closedloop_results.json', results)
    print(f"{results['gpu']} | {results['wall_seconds']:.2f} s | {reserved:,} reserved bytes", flush=True)


if __name__ == '__main__':
    main()
