"""Phase 2A: symbolic stability audit, basins, and finite-audit CUDA simulation."""
import argparse
import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import sympy as sp
import torch
from scipy.stats import binom

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'outputs'
SEED = 42


def symbolic_audit():
    a, b, e, w, eta, z, x, xi, k, f, cw, vref = sp.symbols('alpha beta e w eta z x xi k F0 C v_ref')
    a0, a1, lam = sp.symbols('a0 a1 lambda')
    h = eta * (1-z)
    delta = a*(e*(1-h) + w*xi*h) - b*e
    report = a*(1-h)*(1-x) + b*x
    vec = sp.Matrix([x*(1-x)*(delta*(f+k*(report-vref))-cw), z*(1-z)*(a0+a1*x)])
    jac = vec.jacobian([x,z]).subs({vref: report,cw:delta*f,a0:-a1*x})
    jac = jac.applyfunc(sp.factor)
    bx, bz, d, dz, vx, vz = sp.symbols('B_x B_z Delta Delta_z v_x v_z')
    J2 = sp.Matrix([[bx*d*k*vx,bx*(f*dz+d*k*vz)],[bz*a1,0]])
    direct = J2.subs({bx:x*(1-x),bz:z*(1-z),d:delta,dz:sp.diff(delta,z),vx:sp.diff(report,x),vz:sp.diff(report,z)})
    assert (jac-direct).applyfunc(sp.simplify) == sp.zeros(2)
    aa, ab, ba, bb, bc, ca, cb = sp.symbols('W_x W_z X_w X_x X_z Z_w Z_x')
    J3 = sp.Matrix([[0,aa,ab],[ba,bb,bc],[ca,cb,0]])
    coeff3 = J3.charpoly(lam).all_coeffs()
    co = sp.symbols('c1:6')
    c1,c2,c3,c4,c5 = co
    H = sp.Matrix([[c1,c3,c5,0,0],[1,c2,c4,0,0],[0,c1,c3,c5,0],
                   [0,1,c2,c4,0],[0,0,c1,c3,c5]])
    minors5 = [sp.factor(H[:i,:i].det()) for i in range(1,6)]
    pS,pR,pSup,p,N,gap,u,lam_sh = sp.symbols('p_S p_R p_sup p N d u lambda_s', positive=True)
    probs = [pR,p*pSup,1-pR-p*pSup]
    scores = [sp.S.One,1/p,sp.S.Zero]
    mu = sum(q*v for q,v in zip(probs,scores))
    var = sum(q*v**2 for q,v in zip(probs,scores)) - mu**2
    assert sp.simplify(mu.subs(pR,pS-pSup) - pS) == 0
    assert sp.simplify(var.subs(pR,pS-pSup) - (pS*(1-pS)+(1-p)/p*pSup)) == 0
    cov = (pR-pR*pS)/(N*gap)
    vR=pR*(1-pR)/N
    vHT=var/(N*gap**2)
    mse=(1-lam_sh)**2*vHT+lam_sh**2*(vR+(pR-u)**2)+2*lam_sh*(1-lam_sh)*cov
    oracle=(vHT-cov)/(vHT+vR-2*cov+(pR-u)**2)
    assert sp.simplify(sp.diff(mse,lam_sh).subs(lam_sh,oracle)) == 0
    return {'J2': str(J2), 'P2':str(J2.charpoly(lam).as_expr()),'report_gradients':[str(sp.diff(report,q)) for q in (x,z)],
            'J3':str(J3),'P3_coefficients':[str(c) for c in coeff3],
            'P5':'det(lambda I-A)-k grad(v)^T adj(lambda I-A) u; A=J(k=0), u_i=B_i*d(Delta U_i)/dF_w, anchored at equilibrium',
            'hurwitz5_minors':[str(v) for v in minors5], 'ht_variance':str(var.subs(pR,pS-pSup)),
            'shrinkage_covariance':str(cov),'shrinkage_mse':str(mse), 'shrinkage_oracle':str(oracle),
            'xi_dynamic':'p_sup/[w*(N*d^2*Vmax-pS*(1-pS)+p_sup)] when attainable; p_sup=0 removes xi dependence for p>0',
            'e2_interval':'max(Fmin,C_w/Delta) <= F0 <= min(Fmax,Lfp/(beta*e)); if beta=0 omit ratio'}


def stable_hurwitz(coeff):
    """Leading minors of the Hurwitz matrix of batched monic polynomials."""
    degree = coeff.shape[-1] - 1
    matrix = np.zeros((*coeff.shape[:-1],degree,degree))
    for row in range(degree):
        for col in range(degree):
            index = 2*col-row+1
            if 0 <= index <= degree:
                matrix[...,row,col] = coeff[...,index]
    return np.stack([np.linalg.det(matrix[...,:i,:i]) for i in range(1,degree+1)],axis=-1)


def audit_grid():
    h,xi,b,k,a1 = np.meshgrid(np.linspace(.015,.98,81),np.linspace(.01,.99,61),
                              np.linspace(.01,.79,71),[0.,1.,4.,16.],[-1.,0.,1.],indexing='ij')
    alpha=.8
    delta=alpha*(1-h+xi*h)-b
    vx=b-alpha*(1-h)
    c=4*delta  # equilibrium-preserving cost calibration at each point
    mask=(delta>0)&(vx>0)
    e2=mask&(b*4<=1.25)&(4<=6)
    diagonal=.25*delta*k*vx
    cross=.25*(4*alpha*(1-xi)+delta*k*.5*alpha)
    determinant=-cross*(1-h)*h*a1
    root=np.sqrt((diagonal.astype(complex)**2-4*determinant))
    abscissa=(diagonal+root.real)/2
    criterion=(diagonal>0)|(determinant<0)
    assert np.array_equal(criterion[mask],(abscissa>0)[mask])
    return {'shape':list(h.shape),'evaluations':h.size,'gap_overlap':int(mask.sum()),
            'gap_excluded_by_false_penalty_cap':int((mask&~e2).sum()),
            'e2_overlap':int(e2.sum()), 'e2_unstable':int((e2&criterion).sum()),
            'e2_neutral':int((e2&~criterion).sum()),
            'slice':{'alpha':alpha,'w':1,'eta':1,'x':.5,'F0':4,'Fmax':6,'Lfp':1.25,
                     'cost_calibration_range':[float(c[mask].min()),float(c[mask].max())]}}


def payoffs(s,p, policy='report'):
    """Spec 4.3, Structure II, R-Signal, constant G_a and no saturation near the anchor."""
    w,x,c,y,z = np.moveaxis(s,-1,0)
    e=p['rho']+(1-p['rho'])*w
    h,hc=p['eta']*(1-z),p['etac']*(1-z)
    v=(1-x)*p['a']*(1-h)+x*p['b']
    f=p['F0']+p['k']*(v-p['vref'] if policy=='report' else p['xref']-x)
    fc=p['Fc0']+p['kc']*(p['cref']-c)
    ac=p['ac0']+p['dw']*x+p['dy']*y
    qc=e*(1-hc)+w*p['xi']*hc
    ac_y1=p['ac0']+p['dw']*x+p['dy']
    theta=p['theta_p']*y
    delta=p['a']*(e*(1-h)+w*p['xi']*h)-p['b']*e
    deltac=ac*(qc+theta*(1-qc))-p['bc']*(e+theta*(1-e))
    sup=(1-x)*p['a']*p['eta']+(1-c)*ac*p['etac']
    aw=p['a']*((1-p['rho'])*(1-h)+p['xi']*h)
    ac_gain=ac*((1-p['rho'])*(1-hc)+p['xi']*hc)
    gov=((1-x)*aw*p['nuw']*f+(1-c)*ac_gain*p['nuc']*fc+(1-z)*p['xi']*sup*p['Ga']
         +p['phi']*(p['Mg']-(1-c)*p['Lg'])-p['Cg']-p['xi']*p['review_cost']
         -(x*p['b']+c*p['bc'])*(1-p['rho'])*p['regfp'])
    creator=(1-c)*p['thetay']*ac_y1*(p['Ry0']+w*p['Ry1'])-p['Cy']
    audit=(p['Sa']+p['Ra']-p['b0']-p['bw']*(1-x)*p['a']*p['eta']-p['bc_bribe']*(1-c)*ac*p['etac']
           +w*p['xi']*(p['Fa0']+p['ga']*(1-w)**2)*sup)
    return np.stack(np.broadcast_arrays(gov,delta*f-p['Cw'],deltac*fc-p['Cc'],creator,audit),axis=-1)


def jacobian(s,p,policy='report'):
    perturbed=s[:,None,:]+1e-24j*np.eye(5)
    response=perturbed*(1-perturbed)*payoffs(perturbed,{name:value[:,None] for name,value in p.items()},policy)
    return response.imag.swapaxes(-1,-2)/1e-24


def higher_dimensions():
    rng=np.random.default_rng(SEED)
    results={}
    for dim in (3,5):
        n=20_000
        def draw(lo,hi):
            return rng.uniform(lo,hi,n)
        s=np.column_stack([draw(.35,.98),draw(.2,.8),draw(.2,.8),draw(.2,.8),draw(.03,.48)])
        if dim==3:
            s[:,2:4]=0
        w,x,c,y,z=s.T
        eta=draw(.65,1)
        rho=draw(.1,.45)
        e=rho+(1-rho)*w
        xi=draw(.25,.99)
        a=draw(.6,.98)
        h=eta*(1-z)
        b=a*(1-h+w*xi/e*h*draw(.04,.96))
        p=dict(a=a,b=b,eta=eta,rho=rho,xi=xi,F0=draw(.75,4.),k=draw(.01,12),xref=x,cref=c,
               vref=a*(1-h)*(1-x)+b*x,kc=draw(.3,18),Fc0=draw(.9,3),ac0=draw(.38,.58),
               dw=draw(0,.18),dy=draw(0,.15),bc=draw(.03,.14),etac=draw(.3,.95),theta_p=draw(.05,.45),
               theta_y=draw(.3,.9),Ry0=draw(.3,1.2),Ry1=draw(.1,1.6),nuw=draw(.25,2),nuc=draw(.25,2),
               Ga=draw(.2,1.2),phi=draw(.5,1),Mg=draw(.8,1.4),Lg=draw(.1,.5),review_cost=draw(.015,.15),
               regfp=draw(.05,.3),Sa=draw(.25,.6),Ra=draw(.6,1.5),Fa0=draw(.55,3),ga=draw(.1,1.5),
               bw=draw(.02,.9),bc_bribe=draw(.02,.9))
        p['thetay']=p.pop('theta_y')
        names=('Cg','Cw','Cc','Cy','b0')
        for name in names:
            p[name]=np.zeros(n)
        calibration=payoffs(s,p)
        for i,name in enumerate(names):
            p[name]=calibration[:,i]+(.25 if dim==3 and i in (2,3) else 0)
        valid=(np.min(calibration,axis=1)>0)&(b*e*p['F0']<=1.25)
        s=s[valid]
        p={name:val[valid] for name,val in p.items()}
        w,x,c,y,z=s.T
        assert np.max(np.abs(s*(1-s)*payoffs(s,p)))<1e-12
        J=jacobian(s,p)
        A=jacobian(s,p|{'k':np.zeros(len(s))})
        active=[0,1,4] if dim==3 else list(range(5))
        Jactive=J[:,active,:][:,:,active]
        ev=np.linalg.eigvals(Jactive)
        coeff=np.array([np.poly(row).real for row in ev])
        minors=stable_hurwitz(coeff)
        abscissa=ev.real.max(axis=1)
        rh=np.all(minors>0,axis=1)
        assert np.all(rh[np.abs(abscissa)>1e-9]==(abscissa[np.abs(abscissa)>1e-9]<0))
        e=p['rho']+(1-p['rho'])*w
        h=p['eta']*(1-z)
        delta=p['a']*(e*(1-h)+w*p['xi']*h)-p['b']*e
        vx=p['b']-p['a']*(1-h)
        grad=np.zeros_like(s)
        grad[:,1]=vx
        grad[:,4]=p['a']*p['eta']*(1-x)
        u=np.zeros_like(s)
        u[:,0]=w*(1-w)*(1-x)*p['a']*((1-p['rho'])*(1-h)+p['xi']*h)*p['nuw']
        u[:,1]=x*(1-x)*delta
        assert np.max(np.abs(J-A-p['k'][:,None,None]*u[:,:,None]*grad[:,None,:]))<1e-10
        slope=x*(1-x)*delta*vx   # w diagonal has no report-feedback term
        threshold=-np.trace(A,axis1=1,axis2=2)/slope if dim==5 else np.zeros(len(s))
        above=p['k']>threshold
        assert np.all(abscissa[above]>0)
        truth=np.linalg.eigvals(jacobian(s,p,'truth')).real.max(axis=1)
        def example(i):
            return {'state':s[i].tolist(),'params':{name:float(v[i]) for name,v in p.items()},
                    'J':J[i].tolist(),'coefficients':coeff[i].tolist(),'hurwitz_minors':minors[i].tolist(),
                    'spectrum':[[float(t.real),float(t.imag)] for t in ev[i]],
                    'threshold_trace':float(threshold[i]),'truth_abscissa_full':float(truth[i]),
                    'report_abscissa_full':float(np.linalg.eigvals(J[i]).real.max()),
                    'positive_deterrence':float(delta[i]),'false_penalty':float(p['b'][i]*e[i]*p['F0'][i])}
        examples={}
        for key,mask in [('report_stable',abscissa< -1e-8),('report_unstable',abscissa>1e-8),
                         ('report_unstable_truth_stable',(abscissa>1e-8)&(truth< -1e-8))]:
            if mask.any():
                examples[key]=example(np.flatnonzero(mask)[np.argmax(np.abs(abscissa[mask]))])
        results[str(dim)]={'draws':n,'accepted':len(s),'stable':int(rh.sum()),'unstable':int((abscissa>1e-8).sum()),
                           'above_trace_threshold':int(above.sum()), 'examples':examples}
    return results


def phase_basins():
    alpha,beta,eta,xi,f0,k,cost=.8,.2,.8,.5,4.,4.,1.4
    center=(np.arange(101)+.5)/101
    x,z=np.meshgrid(center,center)
    start=np.stack((x,z),axis=-1).reshape(-1,2)
    torch_start=torch.as_tensor(start,device='cuda')
    sigmoid=torch.sigmoid
    fits={}
    fields={}
    endpoints={}
    for policy in ('report','truth'):
        def derivatives(s):
            x,z=s.unbind(-1)
            h=eta*(1-z)
            r=(alpha*(1-x)+beta*x)*(1-h)
            f=(f0+k*(r-beta if policy=='report' else 1-x)).clamp(0,8)
            return torch.stack(((alpha-beta)*(1-h+xi*h)*f-cost,x-.5),dim=-1)
        def rhs(logits):
            return derivatives(sigmoid(logits))
        v=torch.logit(torch_start)
        for _ in range(16000):
            dt=.005
            a=rhs(v); b=rhs(v+dt*a/2); c=rhs(v+dt*b/2); d=rhs(v+dt*c)
            v=v+dt/6*(a+2*b+2*c+d)
        end=sigmoid(v).cpu().numpy()
        endpoints[policy]=end.reshape(101,101,2)
        corners={f'{i}{j}':int(np.all(np.abs(end-[i,j])<=.01,axis=1).sum()) for i in (0,1) for j in (0,1)}
        s=sp.symbols('x z')
        syx,syz=s
        report=(alpha*(1-syx)+beta*syx)*(1-eta*(1-syz))
        fine=f0+k*(report-beta if policy=='report' else 1-syx)
        # On z-nullclines z=0, z=1, or x=1/2, solve the other nullcline exactly as a polynomial.
        gap=(alpha-beta)*(1-eta*(1-syz)+xi*eta*(1-syz))
        gx=gap*fine-cost
        rhs2=sp.Matrix([syx*(1-syx)*gx,syz*(1-syz)*(syx-.5)])
        candidates=[(i,j) for i in (0,1) for j in (0,1)]
        for fixed,value in ((syz,0),(syz,1),(syx,.5)):
            variable=syx if fixed==syz else syz
            for root in sp.nroots(gx.subs(fixed,value)):
                if abs(complex(root).imag)<1e-10 and 0<float(sp.re(root))<1:
                    variable_value=float(sp.re(root))
                    candidates.append((variable_value,value) if fixed==syz else (value,variable_value))
        eq=[]
        jac=rhs2.jacobian(s)
        for xx,zz in candidates:
            spectrum=np.linalg.eigvals(np.array(jac.subs({syx:xx,syz:zz}),dtype=float))
            count=int(np.all(np.abs(end-[xx,zz])<=.01,axis=1).sum())
            eq.append({'state':[xx,zz],'spectrum':[[t.real,t.imag] for t in spectrum],'initial_conditions_near_endpoint':count})
        low_rect=(end[:,0]<=.49)&(end[:,1]<=.005)
        high_rect=(end[:,0]>=.51)&(end[:,1]>=.90)
        cert={'00':int(low_rect.sum()) if policy=='report' else 0,'11':int(high_rect.sum())}
        if policy=='report':
            assert float(gx.subs({syx:0,syz:.005}))<0
        assert float(gx.subs({syx:1,syz:.90}))>0
        fits[policy]={'corner_counts':corners,'equilibria':eq,'remaining_near_corner':len(end)-sum(corners.values()),
                      'certified_basin_counts':cert,'unclassified':len(end)-sum(cert.values())}
        fields[policy]=derivatives(torch_start).cpu().numpy().reshape(101,101,2)*start.reshape(101,101,2)*(1-start.reshape(101,101,2))
    return {'n':len(start),'time':80,'dt':.005,'endpoint_tolerance':.01,'params':dict(alpha=alpha,beta=beta,eta=eta,xi=xi,F0=f0,k=k,Cw=cost),
            'certification_rectangles':{'00':[0,.49,0,.005],'11':[.51,1,.90,1]},'results':fits},center,fields,endpoints


def audit_moments(x, z, w, xi, alpha, beta, eta, n, shrinkage=.35):
    """Exact multinomial support and clipped estimator moments at a fixed state."""
    p=w*xi
    u=1-x
    ps=alpha*u+beta*x
    sup=alpha*u*eta*(1-z)
    pr=ps-sup
    var=(ps*(1-ps)+(1-p)/p*sup)/(n*(alpha-beta)**2)
    vr=pr*(1-pr)/n
    cov=pr*(1-ps)/(n*(alpha-beta))
    bias=pr-u
    oracle=float(np.clip((var-cov)/(var+vr-2*cov+bias*bias),0,1))
    nr,nfound=np.triu_indices(n+1)
    nfound=nfound-nr
    probs=binom.pmf(nr,n,pr)*binom.pmf(nfound,n-nr,p*sup/(1-pr))
    estimate=(nr/n+nfound/(n*p)-beta)/(alpha-beta)
    assert abs(probs.sum()-1)<1e-12
    assert abs(probs@estimate-u)<1e-12
    assert abs(probs@((estimate-u)**2)-var)<1e-10
    sh=(1-shrinkage)*estimate+shrinkage*nr/n
    return {'xi':float(xi),'p_s':ps,'p_report':pr,'p_suppressed':sup,'u':u,'variance':var,
            'bias_after_clipping':float(probs@np.clip(estimate,0,1)-u),
            'probability_cut':float(probs@((estimate<0)|(estimate>1))),
            'clipped_mse':float(probs@((np.clip(estimate,0,1)-u)**2)),
            'shrinkage':shrinkage,'shrinkage_bias':shrinkage*bias,'shrinkage_mse':float(probs@((sh-u)**2)),
            'clipped_shrinkage_mse':float(probs@((np.clip(sh,0,1)-u)**2)), 'oracle_shrinkage':oracle}


def t2_simulation():
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    torch.cuda.reset_peak_memory_stats()
    w, rho, alpha, beta, eta = .9,.2,.85,.32,.99
    e=rho+(1-rho)*w
    n, n_traj, horizon, audit_interval=32,5000,16.,.1
    ref_x, base, gain, fmax, fp_cap, cost=.60,3.4,8.,6.,1.35,.18
    sigma_x,sigma_z=.08,.10
    target_var=.07
    audit_cost_per_review=.009
    xi_grid=np.array([.001,.003,.01,.025,.05,.10,.20,.30,.40,.55,.70,.85,1.])
    controls=('HT','shrink35','EMA','report','truth')
    initial_z={'moderate':.58,'high':.15}
    device=torch.device('cuda')
    dtype=torch.float64
    initials=np.random.default_rng(SEED).uniform(.22,.28,n_traj)
    loss_weight=2.6
    discount=.06
    results={}
    saved={}
    for name,z0 in initial_z.items():
        def simulate(dt,review_rates):
            torch.manual_seed(SEED)
            cell_shape=(len(review_rates),len(controls),n_traj)
            xi=torch.as_tensor(review_rates[:,None,None],device=device,dtype=dtype)
            p=w*xi
            u=torch.as_tensor(np.log(initials/(1-initials)),device=device,dtype=dtype).expand(cell_shape)
            v=torch.full(cell_shape,float(np.log(z0/(1-z0))),device=device,dtype=dtype)
            accum=torch.zeros((5,*cell_shape),device=device,dtype=dtype)
            ema=torch.full((len(review_rates),n_traj),1-ref_x,device=device,dtype=dtype)
            nx=torch.full(cell_shape,n,device=device,dtype=dtype)
            x_anchor=.25
            rref=alpha*(1-eta*(1-z0))*(1-ref_x)+beta*ref_x
            steps=round(audit_interval/dt)
            paths=[]
            for round_index in range(round(horizon/audit_interval)):
                x,z=torch.sigmoid(u),torch.sigmoid(v)
                deficit=torch.sigmoid(-u)
                h=eta*torch.sigmoid(-v)
                ps=alpha*deficit+beta*x
                sup=alpha*deficit*h
                pr=ps-sup
                reported=torch.binomial(nx,pr)
                found=torch.binomial(nx-reported,p*sup/(1-pr))
                noisy_r=reported/n
                ht=(noisy_r+found/(n*p)-beta)/(alpha-beta)
                emadecay=np.exp(-audit_interval/.40)
                ema=emadecay*ema+(1-emadecay)*ht[:,2]
                obs=torch.stack((ht[:,0],.65*ht[:,1]+.35*noisy_r[:,1],ema,noisy_r[:,3],deficit[:,4]),dim=1)
                refs=torch.as_tensor([1-ref_x,1-ref_x,1-ref_x,rref,1-ref_x],device=device,dtype=dtype)[None,:,None]
                clipped=obs.clamp(0,1)
                f=(base+gain*(clipped-refs)).clamp(0,fmax)
                accum[1] += (f==0)|(f==fmax)
                accum[2] += (obs!=clipped)
                accum[3] += obs-deficit
                accum[4] += clipped-deficit
                for within in range(steps):
                    x,z=torch.sigmoid(u),torch.sigmoid(v)
                    deficit=torch.sigmoid(-u)
                    h=eta*torch.sigmoid(-v)
                    f_truth=(base+gain*(deficit[:,4]-(1-ref_x))).clamp(0,fmax)
                    f[:,4]=f_truth
                    delta=alpha*(e*(1-h)+p*h)-beta*e
                    # Affine-in-x audit payoff on a fixed-w, S0 slice of §4.3.
                    g_z=.45*(x_anchor-x)+.35*(xi-.35)*deficit
                    rate=(-loss_weight*deficit-x*cost-.65*x*beta*e*f.square()/8-.10
                          -audit_cost_per_review*n*p)
                    t=(round_index*steps+within)*dt
                    accum[0] += np.exp(-discount*t)*dt*rate
                    innovations=torch.randn((2,len(review_rates),1,n_traj),device=device,dtype=dtype)
                    u=u+dt*(delta*f-cost+sigma_x**2*(x-.5))+sigma_x*np.sqrt(dt)*innovations[0]
                    v=v+dt*(g_z+sigma_z**2*(z-.5))+sigma_z*np.sqrt(dt)*innovations[1]
                if (round_index+1)%10==0:
                    paths.append(torch.stack((torch.sigmoid(u).mean(-1), torch.sigmoid(v).mean(-1)),dim=-1))
            stats=accum.cpu().numpy()
            stats[1:] /= round(horizon/audit_interval)
            return stats,torch.sigmoid(u).cpu().numpy(),torch.sigmoid(v).cpu().numpy(),torch.stack(paths).cpu().numpy()
        stats,end_x,end_z,paths=simulate(.025,xi_grid)
        saved[f'{name}_welfare']=stats[0]
        saved[f'{name}_end_x']=end_x
        saved[f'{name}_end_z']=end_z
        saved[f'{name}_time_mean']=paths
        saved[f'{name}_xi']=xi_grid
        rows=[]
        maxfine=min(fmax,fp_cap/(beta*e))
        h=eta*(1-z0)
        xi_e2=max(0,(cost/maxfine - alpha*e*(1-h)+beta*e)/(w*alpha*h))
        for j,xiv in enumerate(xi_grid):
            exact=audit_moments(.25,z0,w,xiv,alpha,beta,eta,n)
            exact['conditions']={}
            for i,policy in enumerate(controls):
                welfare=stats[0,j,i]
                exact['conditions'][policy]={'welfare':float(welfare.mean()),'welfare_se':float(welfare.std(ddof=1)/np.sqrt(n_traj)),
                                            'saturation':float(stats[1,j,i].mean()),'observation_clip_rate':float(stats[2,j,i].mean()),
                                            'raw_path_bias':float(stats[3,j,i].mean()),'clipped_path_bias':float(stats[4,j,i].mean()),
                                            'end_compliance':float(end_x[j,i].mean()),'end_audit_honesty':float(end_z[j,i].mean())}
            exact['e2_initial_feasible']=bool(xiv>=xi_e2)
            exact['initial_variance_budget_feasible']=bool(exact['variance']<=target_var)
            exact['nominal_review_cost']=audit_cost_per_review*n*w*xiv
            exact['expected_initial_cost_if_only_R0_reviewed']=exact['nominal_review_cost']*(1-exact['p_report'])
            rows.append(exact)
        refrow=rows[0]
        sup=refrow['p_suppressed']
        ps=refrow['p_s']
        denominator=w*(n*(alpha-beta)**2*target_var-ps*(1-ps)+sup)
        dyn=sup/denominator if denominator>0 else None
        methods={policy:{'unrestricted':max(rows,key=lambda row:row['conditions'][policy]['welfare'])['xi'],
                         'E2_at_initial_state':max((row for row in rows if row['e2_initial_feasible']),
                                                  key=lambda row:row['conditions'][policy]['welfare'])['xi']}
                 for policy in controls}
        for policy in ('HT','shrink35','EMA'):
            eligible=[row for row in rows if row['e2_initial_feasible'] and row['initial_variance_budget_feasible']]
            methods[policy]['E2_and_raw_HT_variance_at_initial_state']=max(eligible,key=lambda row:row['conditions'][policy]['welfare'])['xi'] if eligible else None
        multipliers=[1,2,4,8]
        present_value=round(audit_interval/.025)*round(horizon/audit_interval)
        present_value=.025*np.exp(-discount*.025*np.arange(present_value)).sum()
        sensitivity={}
        for multiplier in multipliers:
            adjusted=lambda row,policy:row['conditions'][policy]['welfare']-(multiplier-1)*present_value*row['nominal_review_cost']
            sensitivity[str(multiplier)]={policy:{'xi':best['xi'],'welfare':adjusted(best,policy)} for policy in controls
                for best in [max((row for row in rows if row['e2_initial_feasible']),key=lambda row:adjusted(row,policy))]}
        refinement={}
        if name=='high':
            test_rates=np.array([.4,.7,1.])
            refined,*_=simulate(.0125,test_rates)
            for rate,runs in zip(test_rates,refined[0]):
                base_row=next(row for row in rows if row['xi']==rate)
                refinement[str(rate)]={policy:{'refined_J':float(val.mean()),
                    'refined_se':float(val.std(ddof=1)/np.sqrt(n_traj)),
                    'change_in_J':float(val.mean()-base_row['conditions'][policy]['welfare'])} for policy,val in zip(controls,runs)}
        results[name]={'z0':z0,'xi_e2':xi_e2,'xi_dyn':dyn,'rows':rows,'welfare_optima':methods,
                       'review_price_multiplier_sensitivity':sensitivity,'time_step_refinement':refinement}
        print(f'T2 {name}: xi_E2={xi_e2:.4f}, xi_dyn={dyn}, HT opt={methods["HT"]}',flush=True)
    return {'parameters':dict(alpha=alpha,beta=beta,w=w,rho=rho,eta=eta,batch_items=n,n_traj_per_cell=n_traj,T=horizon,dt=.025,
                              audit_refresh=audit_interval,variance_budget=target_var,F0=base,k=gain,Fmin=0,Fmax=fmax,Cw=cost,
                              Lfp=fp_cap,loss_weight=loss_weight,discount=discount,c_per_review=audit_cost_per_review,
                              sigma_x=sigma_x,sigma_z=sigma_z),
            'controls':controls,'scenarios':results,'peak_cuda_allocated_mib':torch.cuda.max_memory_allocated()/2**20},saved


def draw_figures(centers,field,endpoint,t2,audit_dir):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap

    plt.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Arial','DejaVu Sans'],'pdf.fonttype':42,
                         'svg.fonttype':'none','axes.spines.top':False,'axes.spines.right':False,
                         'font.size':9,'axes.titlesize':11,'axes.labelsize':10,'legend.fontsize':8.5})
    folder=OUT/'figures'
    folder.mkdir(exist_ok=True)
    def export(fig,name):
        if audit_dir:
            sys.path.insert(0,str(audit_dir))
            from audit_panel_alignment import require_matplotlib_panel_alignment
            require_matplotlib_panel_alignment(fig,json_out=str(ROOT/'cache'/f'{name}.alignment.json'),
                                               tolerance_pt=1.5,gutter_tolerance_pt=1.5,strict=True)
        fig.savefig(folder/f'{name}.pdf',dpi=300,bbox_inches='tight')
        fig.savefig(folder/f'{name}.png',dpi=200,bbox_inches='tight')
        plt.close(fig)

    fig,axes=plt.subplots(1,2,figsize=(7.4,3.15),sharex=True,sharey=True,layout='constrained')
    for index,(ax,policy,title) in enumerate(zip(axes,('report','truth'),('Report feedback','True-state feedback'))):
        final=endpoint[policy]
        xx,zz=final[...,0],final[...,1]
        low=(xx<=.49)&(zz<=.005)&(policy=='report')
        high=(xx>=.51)&(zz>=.90)
        cls=np.where(low,0,np.where(high,2,1))
        ax.imshow(cls,origin='lower',extent=(0,1,0,1),cmap=ListedColormap(['#F5C8AD','#F4F4F4','#B7D9EC']),
                  vmin=0,vmax=2,interpolation='none')
        ax.streamplot(centers,centers,field[policy][...,0],field[policy][...,1],density=.85,color='#2B3E48',linewidth=.6,arrowsize=.65)
        ax.set(xlim=(0,1),ylim=(0,1),xlabel='Watermark compliance $x_w$')
        ax.set_title(f'({chr(97+index)}) {title}',loc='left')
    axes[0].set_ylabel('Audit honesty $z$')
    export(fig,'phase2a_structure_I_basins')

    fig,axes=plt.subplots(1,2,figsize=(7.8,3.7),layout='constrained')
    colors={'HT':'#0072B2','shrink35':'#D55E00','EMA':'#009E73','report':'#CC79A7','truth':'#666666'}
    high=t2['scenarios']['high']
    moderate=t2['scenarios']['moderate']
    for record,label,style in [(high,'High suppression','-'),(moderate,'Moderate suppression','--')]:
        xx=np.array([row['xi'] for row in record['rows']])
        axes[0].loglog(xx,[row['variance'] for row in record['rows']],style,label=label,color='#0072B2')
    axes[0].axhline(t2['parameters']['variance_budget'],color='#D55E00',linewidth=1,label='Variance budget')
    axes[0].set(xlabel='Review probability $\\xi$',ylabel='Raw HT+RG variance')
    axes[0].set_title('(a) Conditional variance',loc='left')
    axes[0].legend(frameon=False,ncol=2,loc='upper center',bbox_to_anchor=(.5,-.27))
    axes[1].axvline(high['xi_e2'],color='.65',linestyle=':',label='Initial E2 bound')
    for name in t2['controls']:
        yy=np.array([row['conditions'][name]['welfare'] for row in high['rows']])
        se=np.array([row['conditions'][name]['welfare_se'] for row in high['rows']])
        axes[1].plot(xx,yy,label={'shrink35':'Shrinkage','HT':'HT+RG','EMA':'EMA','report':'Reports','truth':'Truth'}[name],color=colors[name])
        axes[1].fill_between(xx,yy-1.96*se,yy+1.96*se,color=colors[name],alpha=.10,linewidth=0)
    axes[1].set(xlabel='Review probability $\\xi$',ylabel='Discounted welfare')
    axes[1].set_title('(b) High suppression',loc='left')
    axes[1].legend(frameon=False,ncol=3,loc='upper center',bbox_to_anchor=(.5,-.27))
    for ax in axes:
        ax.grid(alpha=.25)
    export(fig,'phase2a_xi_tradeoff')


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--figure-audit-dir',type=Path)
    parser.add_argument('--figures-only',action='store_true')
    args=parser.parse_args()
    if args.figures_only:
        result=json.loads((OUT/'theory_e2_e4_xi_results.json').read_text(encoding='utf-8'))
        with np.load(OUT/'theory_e2_e4_xi_arrays.npz') as saved:
            field={name:saved[f'basin_{name}_field'] for name in ('report','truth')}
            end={name:saved[f'basin_{name}_endpoint'] for name in ('report','truth')}
            draw_figures(saved['basin_axis'],field,end,result['T2'],args.figure_audit_dir)
        return
    if not torch.cuda.is_available():
        raise RuntimeError('Phase 2A requires CUDA')
    began=perf_counter()
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    symbolic=symbolic_audit()
    grid=audit_grid()
    high=higher_dimensions()
    print(f'T1 2D overlap {grid["e2_overlap"]}; 3D and 5D stable counts {[high[k]["stable"] for k in high]}',flush=True)
    basins,center,field,end=phase_basins()
    print('Basins:',{k:v['corner_counts'] for k,v in basins['results'].items()},flush=True)
    t2,arrays=t2_simulation()
    arrays['basin_axis']=center
    for name in field:
        arrays[f'basin_{name}_field']=field[name]
        arrays[f'basin_{name}_endpoint']=end[name]
    np.savez_compressed(OUT/'theory_e2_e4_xi_arrays.npz',**arrays)
    result={'symbolic':symbolic,'grid_2d':grid,'full_ledger':high,'basins':basins,'T2':t2,
            'run':{'gpu':torch.cuda.get_device_name(),'torch':torch.__version__,'seed':SEED,'seconds':perf_counter()-began}}
    (OUT/'theory_e2_e4_xi_results.json').write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf-8')
    draw_figures(center,field,end,t2,args.figure_audit_dir)
    print(f'Theory audit complete in {perf_counter()-began:.2f} s',flush=True)


if __name__=='__main__':
    main()
