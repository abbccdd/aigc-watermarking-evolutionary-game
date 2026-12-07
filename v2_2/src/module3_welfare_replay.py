"""Replay the Round-2 benchmark with additional quadrature accumulators."""
import ctypes as ct
import importlib.util
from pathlib import Path

import numpy as np
from scipy.stats import t as student
import torch


HERE = Path(__file__).resolve().parent
WINDOW_FIELDS = ('infringement','compliance','audit_base','fp_weight','fp_fine','fp_fine2',
                 'fp_below_oracle','fp_above_oracle','deterrence_shortfall','deterrence_excess',
                 'fp_uncapped_difference')
TERMS = ('infringement','compliance','false_penalty_mean','false_penalty_variance','audit_base','review')
CONTRASTS = (
    ('FFT EB vs HT','fixed_honesty__fft__composite__severe','Empirical_Bayes_Shrink','HT'),
    ('CNN EB vs HT','fixed_honesty__cnn__composite__severe','Empirical_Bayes_Shrink','HT'),
    ('FFT Kalman vs EMA','fixed_honesty__fft__composite__severe','Adaptive_Kalman','EMA_fixed'),
    ('Prop2 Xi vs HT','t2_moderate_xi_0.40','Adaptive_Xi','HT'),
    ('FFT EB vs HT, evolving','evolving_honesty__fft__composite__severe','Empirical_Bayes_Shrink','HT'),
    ('CNN EB vs HT, evolving','evolving_honesty__cnn__composite__severe','Empirical_Bayes_Shrink','HT'),
    ('FFT EMA vs HT','fixed_honesty__fft__composite__severe','EMA_fixed','HT'),
    ('FFT Kalman vs HT','fixed_honesty__fft__composite__severe','Adaptive_Kalman','HT'),
)


def instrument(method_count):
    """Preserve the existing dynamics and add moments over [0,2], [2,6], [6,T]."""
    source = (HERE/'t2_closedloop.cu').read_text(encoding='utf-8').split('extern "C" __global__ void hopf(')[0]
    assert method_count==11 and len(WINDOW_FIELDS)==11
    edits = {
        'int steps, int pilot, int methods)': 'int steps, int pilot, int methods, int selection)',
        'int path = id % paths, method = id / paths;': '''int path = id % paths, method = id / paths;
    for (int m=0, pos=-1; m<11; ++m) {
        pos += (selection >> m) & 1;
        if (((selection >> m) & 1) && pos == method) { method=m; break; }
    }
    double moments[3][11] = {};''',
        'instant_discount*=discount;': '''const int window=t*dt<2. ? 0 : (t*dt<6. ? 1 : 2);
        const double w0=.5*dt*instant_discount, w1=w0*discount;
        const double q0=cfg->mu_fp*false_rate*x/8., q1=cfg->mu_fp*false_rate*xn/8.;
        const double target0=clip(cfg->f0+cfg->gain*(u-uref),0.,cfg->fine_max);
        const double target1=clip(cfg->f0+cfg->gain*(un-uref),0.,cfg->fine_max);
        const double df0=fine-target0, df1=fn-target1;
        const double pp0=q0*df0*(fine+target0), pp1=q1*df1*(fn+target1);
        const double df_raw=cfg->f0+cfg->gain*(control-anchor);
        double* flow=moments[window];
        flow[0]+=2.6*(w0*u+w1*un);
        flow[1]+=cfg->cw*(w0*x+w1*xn);
        flow[2]+=w0*(cfg->cg+cfg->sa*(1.-h))+w1*(cfg->cg+cfg->sa*(1.-hn));
        flow[3]+=w0*q0+w1*q1;
        flow[4]+=w0*q0*fine+w1*q1*fn;
        flow[5]+=w0*q0*square(fine)+w1*q1*square(fn);
        flow[6]+=w0*fmin(0.,pp0)+w1*fmin(0.,pp1);
        flow[7]+=w0*fmax(0.,pp0)+w1*fmax(0.,pp1);
        flow[8]+=w0*fmax(0.,-df0*delta)+w1*fmax(0.,-df1*delta);
        flow[9]+=w0*fmax(0.,df0*delta)+w1*fmax(0.,df1*delta);
        flow[10]+=w0*q0*(square(fine)-square(df_raw))+w1*q1*(square(fn)-square(df_raw));
        instant_discount*=discount;''',
        'for (int k=0; k<15; ++k) output[id*15+k]=row[k];': '''for (int k=0; k<15; ++k) output[id*48+k]=row[k];
    for (int j=0; j<3; ++j) for (int k=0; k<11; ++k)
        output[id*48+15+j*11+k]=moments[j][k];''',
    }
    for old,new in edits.items():
        assert source.count(old)==1, old
        source = source.replace(old,new)
    return source.encode('ascii')


def load_kernel(source):
    torch.cuda.init()
    torch.empty(1,device='cuda')  # Establish the driver context on this thread.
    libraries = Path(torch.__file__).parent/'lib'
    compiler = ct.CDLL(str(libraries/'nvrtc64_120_0.dll'))
    driver = ct.WinDLL('nvcuda.dll')

    def check(status):
        if status:
            raise RuntimeError(f'NVRTC/driver status {status}')

    program = ct.c_void_p()
    check(compiler.nvrtcCreateProgram(ct.byref(program),source,b'module3_replay.cu',0,None,None))
    try:
        major,minor = torch.cuda.get_device_capability()
        opts = (ct.c_char_p*3)(f'--gpu-architecture=compute_{major}{minor}'.encode(),b'--std=c++17',b'--fmad=false')
        if compiler.nvrtcCompileProgram(program,len(opts),opts):
            size = ct.c_size_t()
            check(compiler.nvrtcGetProgramLogSize(program,ct.byref(size)))
            error = ct.create_string_buffer(size.value)
            check(compiler.nvrtcGetProgramLog(program,error))
            raise RuntimeError(error.value.decode())
        size = ct.c_size_t()
        check(compiler.nvrtcGetPTXSize(program,ct.byref(size)))
        ptx = ct.create_string_buffer(size.value)
        check(compiler.nvrtcGetPTX(program,ptx))
    finally:
        check(compiler.nvrtcDestroyProgram(ct.byref(program)))
    module,fn = ct.c_void_p(),ct.c_void_p()
    check(driver.cuModuleLoadData(ct.byref(module),ptx))
    check(driver.cuModuleGetFunction(ct.byref(fn),module,b'benchmark'))

    def run(noise,initial,config,methods):
        steps,_,paths = noise.shape
        count = paths*len(methods)
        out = torch.empty((len(methods),paths,48),dtype=torch.float64,device='cuda')
        mask = sum(1<<index for index in methods)
        args = [ct.c_void_p(x.data_ptr()) for x in (noise,initial,config,out)]
        args.extend(ct.c_int(x) for x in (paths,1,16,steps,0,len(methods),mask))
        ptrs = (ct.c_void_p*len(args))(*(ct.addressof(x) for x in args))
        stream = ct.c_void_p(torch.cuda.current_stream().cuda_stream)
        check(driver.cuLaunchKernel(fn,(count+127)//128,1,1,128,1,1,0,stream,ptrs,None))
        return out.cpu().numpy()

    return run


def paired(sample):
    avg = float(sample.mean())
    radius = student.ppf(.975,len(sample)-1)*sample.std(ddof=1)/np.sqrt(len(sample))
    return dict(mean=avg,ci95=[float(avg-radius),float(avg+radius)])


def summarize(replayed, original):
    moments = replayed.reshape(-1,3,len(WINDOW_FIELDS))
    per_path = moments.sum(axis=1)
    np.testing.assert_allclose(per_path[:,5],original[:,14],atol=3e-12,rtol=0)
    np.testing.assert_allclose(-per_path[:,[0,1,2,5]].sum(axis=1)-original[:,7],
                               original[:,5],atol=3e-12,rtol=0)
    means = per_path.mean(axis=0)
    Q,QF,QF2 = means[3:6]
    mu = QF/Q
    mean_fp = Q*mu**2
    var_fp = QF2-mean_fp
    assert var_fp>=-1e-13
    losses = np.r_[means[:2],mean_fp,var_fp,means[2],original[:,7].mean()]
    np.testing.assert_allclose(losses.sum(),-original[:,5].mean(),atol=1e-12,rtol=0)
    return dict(losses=dict(zip(TERMS,losses.tolist())),fp_weight=Q,weighted_fine=mu,
                weighted_fine_variance=var_fp/Q,window_means=moments.mean(axis=0).tolist(),
                J=float(original[:,5].mean()), MSE_ctrl=float(original[:,2].mean()))


def replay(gpu, archive):
    spec = importlib.util.spec_from_file_location('module3_round2',HERE/'02_t2_gpu_empirical_closedloop.py')
    r2 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(r2)
    all_methods = r2.METHODS+r2.REFERENCES
    run = load_kernel(instrument(len(all_methods)))
    torch.manual_seed(42)
    torch.cuda.reset_peak_memory_stats()
    paths = gpu['paths']
    noise = r2.normal(2560,paths,42,dims=2)
    cells,arrays,originals,adaptive = {},{},{},{}
    max_error,residual,segments,n_paths = 0.,0.,0,0
    for key,case in gpu['benchmark'].items():
        if case['regime']=='indifference':
            continue
        selection = {'HT','Adaptive_Xi','RTruth_Neyman'}
        for _,cell,first,second in CONTRASTS:
            if cell==key:
                selection.update((first,second))
        indices = [i for i,m in enumerate(case['methods']) if m in selection]
        params = case['parameters']
        rates = [params['rate'].get(method,params['w']*params['xi']) for method in all_methods]
        config = r2.tensor([params[k] for k in r2.BENCH_CONFIG]+rates)
        x0 = r2.tensor(archive['benchmark__initial_x_'+case['regime']])
        old = archive['benchmark__'+key][-1,indices]
        values = run(noise[:round(case['horizon']/.00625)],x0,config,indices)
        max_error = max(max_error,float(np.max(abs(values[:,:,:15]-old))))
        np.testing.assert_allclose(values[:,:,:15],old,atol=3e-11,rtol=0)
        methods = [case['methods'][i] for i in indices]
        originals[key] = dict(zip(methods,old))
        n_paths += len(indices)*paths
        cells[key] = {}
        for method,y,z in zip(methods,values,old):
            arrays[f'welfare__{key}__{method}'] = y[:,15:].reshape(paths,3,len(WINDOW_FIELDS))
            cells[key][method] = summarize(y[:,15:],z)
            per_path = arrays[f'welfare__{key}__{method}'].sum(axis=1)
            residual = max(residual,float(np.max(abs(-per_path[:,[0,1,2,5]].sum(axis=1)-z[:,7]-z[:,5]))))
            segments += 1
        delta = originals[key]['Adaptive_Xi'][:,5]-originals[key]['HT'][:,5]
        adaptive[key] = paired(delta)

    contrasts = []
    for label,key,first,second in CONTRASTS:
        new,old = [cells[key][m] for m in (first,second)]
        diff = originals[key][first]-originals[key][second]
        deltas = np.array([old['losses'][t]-new['losses'][t] for t in TERMS])
        np.testing.assert_allclose(deltas.sum(),diff[:,5].mean(),atol=2e-12,rtol=0)
        contrasts.append(dict(label=label,cell=key,method=first,reference=second,terms=deltas.tolist(),
                              welfare=paired(diff[:,5]),MSE_ctrl=paired(diff[:,2]),
                              windows_signed_loss_change=(np.array(new['window_means'])-old['window_means']).tolist()))
    assert sum(v['ci95'][0]>0 for k,v in adaptive.items() if 'honesty' in k)==12
    assert adaptive['t2_moderate_xi_0.40']['ci95'][1]<0
    assert all(r['MSE_ctrl']['ci95'][1]<0 and r['welfare']['ci95'][1]<0 for r in contrasts[:3])
    arrays['welfare_contrasts'] = np.array([r['terms'] for r in contrasts])
    result = dict(gpu=torch.cuda.get_device_name(),device_peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                  matched_method_cells=segments,matched_paths=n_paths,max_archived_residual=max_error,
                  max_welfare_accounting_residual=residual,terms=list(TERMS),window_fields=list(WINDOW_FIELDS),
                  windows='[0,2), [2,6), [6,T]',cells=cells,contrasts=contrasts,adaptive_Xi=adaptive)
    return result,arrays
