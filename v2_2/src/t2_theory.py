"""Exact probability, information and acquisition calculations for T2."""
import hashlib
import json
from pathlib import Path
import runpy

import numpy as np
import sympy as sp
from scipy.optimize import brentq, differential_evolution, minimize_scalar
from scipy.special import gammaln, xlogy
from scipy.stats import binom, hypergeom


OUT = Path(__file__).resolve().parents[1]/'outputs'
INPUT = OUT.parents[1]/'v2/outputs'
DATA = ('watermark_scores_empirical.npz', 'watermark_roc_summary.json',
        'empirical_mechanism_bridge.json')
FROZEN_T2 = INPUT/'theory_e2_e4_xi_results.json'
FROZEN_LEDGER = INPUT.parent/'src/02_theory_e2_e4_xi_audit.py'
LEDGER_KEYS = ('a','b','eta','rho','xi','F0','ac0','dw','etac','nuw','nuc','Fc0',
               'Ga','phi','Mg','Lg','Cg','review_cost','regfp','Cw','Sa','Ra','b0',
               'bw','bc_bribe','Fa0','ga')
DETECTORS = ('kgw__paraphrase', 'fft__composite', 'cnn__composite')


def write_json(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf-8')


def load_inputs():
    hashes = {name: hashlib.sha256((INPUT/name).read_bytes()).hexdigest() for name in DATA}
    with np.load(INPUT/DATA[0]) as data:
        scores = {k: data[k] for k in data.files if k.endswith(('__positive','__negative'))}
    roc, bridge = (json.loads((INPUT/name).read_text(encoding='utf-8')) for name in DATA[1:])
    return scores, roc, bridge, hashes


def mix_rates(scores, detector, threshold, gamma):
    clean = detector.split('__')[0]+'__clean'
    hits = {k: np.mean(scores[k] >= threshold) for k in
            (clean+'__positive', clean+'__negative', detector+'__positive', detector+'__negative')}
    a = 1-hits[clean+'__negative']
    b = 1-((1-gamma)*hits[clean+'__positive']+gamma*hits[detector+'__positive'])
    mixed_neg = (1-gamma)*hits[clean+'__negative']+gamma*hits[detector+'__negative']
    return a, b, hits[detector+'__positive'], mixed_neg


def truth_components(u, h, a, b):
    ap = a*(1-h)
    r = u*ap+(1-u)*b
    m0 = u*(1-ap)/(1-r) if r<1 else 0.
    m1 = u*ap/r if r>0 else 0.
    return r, r*(1-r)*(m1-m0)**2, m0*(1-m0), m1*(1-m1)


def signal_components(u, h, a, b):
    d = a-b
    s, sup = b+d*u, h*a*u
    return s, sup, (1-s)/(1-s+sup), d


def symbolic():
    u,h,a,b,p,n = sp.symbols('u h alpha beta p N', positive=True)
    r,q = sp.symbols('r q', positive=True)
    s = b+(a-b)*u
    probs = sp.Matrix([r,p*(1-r)*q,p*(1-r)*(1-q),(1-p)*(1-r)])
    jac = probs.jacobian([r,q])
    fisher = (n*jac.T*sp.diag(*[1/v for v in probs])*jac).applyfunc(sp.factor)
    diagonal = sp.diag(n/(r*(1-r)), n*p*(1-r)/(q*(1-q)))
    zero = {'fisher_factorization': list((fisher-diagonal).applyfunc(sp.simplify))}
    result = {'Fisher_r_q': str(fisher), 'structures': {}}
    for name, sup in [('I',h*s),('II',h*a*u)]:
        rr = s-sup
        qq = sup/(1-rr)
        dmap = sp.Matrix([rr,qq]).jacobian([u,h])
        gradient = sp.Matrix([[1-q,1-r]])
        expected = (s*(1-s)+(1/p-1)*sup*(1-s)/(1-rr))/n
        crlb = (gradient*fisher.inv()*gradient.T)[0]
        zero[name+'_crlb'] = sp.factor(crlb.subs({r:rr,q:qq})-expected)
        zero[name+'_delta_map'] = list((sp.Matrix([[1-qq,1-rr]])*dmap-
                                       sp.Matrix([[a-b,0]])).applyfunc(sp.factor))
        ht = (s*(1-s)+(1/p-1)*sup)/n
        zero[name+'_gap'] = sp.factor(ht-expected-(1/p-1)*sup**2/(n*(1-rr)))
        result['structures'][name] = {'det_map': str(sp.factor(dmap.det())),
                                      'I_u_h': str(dmap.T*diagonal.subs({r:rr,q:qq})*dmap),
                                      'CRLB_u':str(expected/(a-b)**2)}
    pi0,pi1,s0,s1,c0,c1,t = sp.symbols('pi0 pi1 s0 s1 c0 c1 t', positive=True)
    lhs = (pi0*c0*pi1*c1)*(s0/sp.sqrt(c0)/ (s1/sp.sqrt(c1)))
    zero['neyman_ratio'] = sp.simplify(lhs-pi0*pi1*sp.sqrt(c0)*c1**sp.Rational(3,2)*s0/s1)
    P = pi0*c0*s0/sp.sqrt(c0)+pi1*c1*s1/sp.sqrt(c1)
    A,C = sp.symbols('A C', positive=True)
    objective = (C+t*P)*(A+P/t)
    zero['cauchy_gap'] = sp.expand(objective-(sp.sqrt(C*A)+P)**2-
                                 P*(sp.sqrt(A*t)-sp.sqrt(C/t))**2)
    B,c,G,D,E,tau,z = sp.symbols('B C G D E tau s')
    m = sp.Matrix([[0,B,G],[c,0,0],[D/tau,E/tau,-1/tau]])
    coeff = [1,1/tau,-B*c-G*D/tau,-c*(B+G*E)/tau]
    zero['hopf_charpoly'] = sp.simplify(m.charpoly(z).as_expr()-sum(v*z**(3-i) for i,v in enumerate(coeff)))
    zero['hopf_routh'] = sp.factor(coeff[1]*coeff[2]-coeff[3]-G*(c*E*tau-D)/tau**2)
    zero['hopf_factorization'] = sp.factor((sum(v*z**(3-i) for i,v in enumerate(coeff))-
                                          (z+1/tau)*(z*z+coeff[2])).subs(tau,D/(c*E)))
    ell, m, k, theta, fallback = sp.symbols('L m K theta a0', positive=True)
    zero['wor_fpc_total_variance'] = sp.factor(theta*(1-theta)/ell+
                                              (1/m-1/ell)*theta*(1-theta)-theta*(1-theta)/m)
    zero['conditional_m0_bias'] = sp.expand(ell*((1-p)**ell*fallback+
                                         (1-(1-p)**ell)*theta)-ell*theta-
                                         ell*(1-p)**ell*(fallback-theta))
    zero['signal_E2_floor'] = sp.factor((a*(1-h)-b)+h*a*((sp.Symbol('d0')-a*(1-h)+b)/(h*a))-
                                       sp.Symbol('d0'))
    vH,vR,cov,bias,lam = sp.symbols('V_H V_R C_HR b_R lambda')
    risk = (1-lam)**2*vH+lam**2*(vR+bias*bias)+2*lam*(1-lam)*cov
    zero['shrink_optimum'] = sp.factor(sp.diff(risk,lam).subs(lam,(vH-cov)/(vH+vR+bias*bias-2*cov)))
    for msize in (2,3):
        block = sp.Matrix(msize,msize,sp.symbols(f'A:{msize*msize}'))
        act = sp.Matrix(sp.symbols(f'g:{msize}'))
        obs = sp.Matrix([sp.symbols(f'd:{msize}')])
        plant = z*sp.eye(msize)-block
        full = plant.row_join(-act).col_join((-obs/tau).row_join(sp.Matrix([[z+1/tau]])))
        zero[f'augmented_block_{msize}'] = sp.expand(full.det(method='berkowitz')-
                                (z+1/tau)*plant.det()+(obs*plant.adjugate()*act)[0]/tau)
    # Theorem 4 exact conditional bias decomposition & mean cancellation.
    L_sym, N_sym, pR_sym, psup_sym, t0_sym = sp.symbols('L_cnt N_tot p_R p_sup theta_0', positive=True)
    th_sup = psup_sym / (1 - pR_sym)
    pS_rel = pR_sym + psup_sym
    cond_bias_exact = (1 - L_sym / N_sym) + (L_sym / N_sym) * th_sup - pS_rel + (L_sym / N_sym) * (t0_sym - th_sup) * (1 - p)**L_sym
    cond_bias_alt = ((N_sym - L_sym) / N_sym) + (L_sym / N_sym) * ((1 - p)**L_sym * t0_sym + (1 - (1 - p)**L_sym) * th_sup) - pS_rel
    zero['th4_conditional_bias_decomposition'] = sp.simplify(cond_bias_exact - cond_bias_alt)
    zero['th4_first_three_terms_cancel_in_expectation'] = sp.simplify(((1 - L_sym / N_sym) + (L_sym / N_sym) * th_sup - pS_rel).subs(L_sym, N_sym * (1 - pR_sym)))
    # Theorem 3 variance-floor inequality algebra.
    w_sym, xi_sym, d_det, V_sym, pS_sym = sp.symbols('w_var xi_var d_det V_var p_S_var', positive=True)
    K_var = N_sym * d_det**2 * V_sym - pS_sym * (1 - pS_sym) + psup_sym
    var_ht = (pS_sym * (1 - pS_sym) + (1 / (w_sym * xi_sym) - 1) * psup_sym) / (N_sym * d_det**2)
    zero['th3_variance_floor_identity'] = sp.simplify((var_ht - V_sym) - (psup_sym - w_sym * xi_sym * K_var) / (N_sym * d_det**2 * w_sym * xi_sym))
    # Theorem 2 structural diagonal invariance (j_ww = j_zz = 0 on honest/collusive interior).
    coords_lg, _, gaps_lg, _ = ledger_gaps()
    zero['th2_jww_structural_zero'] = sp.simplify(sp.diff(gaps_lg[0], coords_lg[0]))
    zero['th2_jzz_structural_zero'] = sp.simplify(sp.diff(gaps_lg[2], coords_lg[2]))
    # Theorem 7 Part 2 general eta_w parameterization (z* = 1 - h_w/eta_w, J12, v_z).
    xw_star, eta_g, F0_g, k_g, lam_g, a1_g = sp.symbols('xw_star eta_g F0_g k_g lam_g a1_g', positive=True)
    h_g = sp.Symbol('h_g', positive=True)
    z_star_g = 1 - h_g / eta_g
    J12_g = xw_star * (1 - xw_star) * F0_g * a * eta_g * (1 - xi_sym)
    J21_g = -z_star_g * (1 - z_star_g) * a1_g
    Gx_g = xw_star * (1 - xw_star) * (a * (1 - h_g + xi_sym * h_g) - b) * k_g
    vx_g = b - a * (1 - h_g)
    vz_g = (1 - xw_star) * a * eta_g
    psi_x_g = -(1 - lam_g) + lam_g * vx_g
    psi_z_g = lam_g * vz_g
    J_gen = sp.Matrix([[0, J12_g, Gx_g], [J21_g, 0, 0], [psi_x_g / tau, psi_z_g / tau, -1 / tau]])
    P_gen_expected = z**3 + z**2 / tau + (-J12_g * J21_g - Gx_g * psi_x_g / tau) * z - J21_g * (J12_g + Gx_g * psi_z_g) / tau
    zero['th7_general_eta_charpoly'] = sp.expand(J_gen.charpoly(z).as_expr() - P_gen_expected)
    c_gen = sp.Poly(P_gen_expected, z).all_coeffs()
    zero['th7_general_eta_H2'] = sp.factor(c_gen[1] * c_gen[2] - c_gen[3] - Gx_g * (J21_g * psi_z_g * tau - psi_x_g) / tau**2)
    zero['th7_eta1_reduction'] = [sp.simplify(z_star_g.subs(eta_g, 1) - (1 - h_g)),
                                  sp.simplify(J12_g.subs(eta_g, 1) - xw_star * (1 - xw_star) * F0_g * a * (1 - xi_sym)),
                                  sp.simplify(vz_g.subs(eta_g, 1) - (1 - xw_star) * a)]
    for label, val in zero.items():
        if isinstance(val,list):
            assert all(v==0 for v in val), (label,val)
        else:
            assert val==0, (label,val)
    result['zero_residuals'] = {k: str(v) for k,v in zero.items()}
    result['versions'] = {'sympy':sp.__version__,'numpy':np.__version__}
    return result


def finite_cost(N, u, h, a, b, p):
    s, sup, psi, d = signal_components(u,h,a,b)
    L = np.arange(N+1)
    theta = 1-psi
    dist = binom.pmf(L,N,1-s+sup)
    m = np.arange(N+1)[:,None]
    dist_m = binom.pmf(m,L,p)
    inv = np.divide(1.,m,out=np.zeros_like(m,dtype=float),where=m>0)
    offset = (N-L+L*theta)/N-s
    delta = L/N*(.5-theta)
    bias = dist @ (dist_m[0]*delta)/d
    bern = dist @ (offset**2+dist_m[0]*(2*offset*delta+delta**2)+
                   (dist_m*inv).sum(axis=0)*(L/N)**2*theta*(1-theta))/d**2
    draws = np.maximum(1,np.ceil(p*L)).astype(int)
    draws[0] = 0
    inv_w = np.divide(1.,draws,out=np.zeros_like(L,dtype=float),where=draws>0)
    wor = dist @ (offset**2+(L/N)**2*theta*(1-theta)*inv_w)/d**2
    m0 = dist @ dist_m[0]-dist[0]
    return bias, bern, wor, m0, dist @ draws, p*(1-s+sup)*N


def hg_verify(N, u, h, a, b, p):
    s, sup, psi, d = signal_components(u,h,a,b)
    theta = 1-psi
    bias, mse = 0.,0.
    errors = []
    for L in range(N+1):
        lead = binom.pmf(L,N,1-s+sup)
        if not L:
            bias += lead*(1-s)/d
            mse += lead*((1-s)/d)**2
            continue
        m = max(1,int(np.ceil(p*L)))
        K = np.arange(L+1)[None,:]
        j = np.arange(m+1)[:,None]
        mass = hypergeom.pmf(j,L,K,m)
        pred = (N-L+L*j/m)/N
        exact = (N-L+K)/N
        theory = np.zeros_like(K,dtype=float) if L==1 else (L/N)**2*(K/L)*(1-K/L)*(L-m)/(m*(L-1))
        errors.extend(np.abs((mass*(pred-exact)**2).sum(axis=0)-theory).ravel())
        weights = mass*binom.pmf(K,L,theta)
        bias += lead*np.sum(weights*(pred-s))/d
        mse += lead*np.sum(weights*(pred-s)**2)/d**2
    return dict(bias=float(bias), mse=float(mse), max_fpc_residual=float(max(errors)))


def worst(u_max_h, a, b, p, N):
    h = u_max_h
    d = a-b
    factor = 1/p-1
    c = h*a
    ht_u = np.clip((d*(1-2*b)+factor*c)/(2*d*d),0,1)
    def derivative(u):
        t = 1-b-d*u
        return d*(1-2*(b+d*u))+factor*(c*t*t-d*(c*u)**2)/(t+c*u)**2
    u = 0. if derivative(0.)<=0 else (1. if derivative(1.)>=0 else brentq(derivative,0.,1.))
    return [(float(x),float((s*(1-s)+factor*sup*(psi if i else 1))/(N*d*d)))
            for i,x in enumerate((ht_u,u)) for s,sup,psi,_ in [signal_components(x,h,a,b)]]


def finite_minimax_bounds(N, a, b, hmax, p):
    # A two-point prior gives a genuine all-estimator finite-sample bound.
    counts = np.array([(i,j,k,N-i-j-k) for i in range(N+1) for j in range(N-i+1)
                       for k in range(N-i-j+1)])
    constants = gammaln(N+1)-gammaln(counts+1).sum(axis=1)
    d = a-b
    def likelihood(u,h):
        s, sup = b+d*u, a*h*u
        q = np.array([s-sup,p*sup,p*(1-s),(1-p)*(1-s+sup)])
        return np.exp(constants+xlogy(counts,q).sum(axis=1))
    def risk(point):
        u0,u1,h0,h1 = point
        L0,L1 = likelihood(u0,h0),likelihood(u1,h1)
        den=L0+L1
        return float(.5*(u0-u1)**2*np.sum(np.divide(L0*L1,den,out=np.zeros_like(den),where=den>0)))
    opt = differential_evolution(lambda x:-risk(x),[(0.,1.),(0.,1.),(0.,hmax),(0.,hmax)],
                                 rng=np.random.default_rng(42),maxiter=100,popsize=8,tol=1e-7)
    # A globally valid upper bound from an explicit linear shrinkage of unbiased HT.
    def risk_upper(w):
        scaling = (1-w)**2/(N*d*d)
        c2 = w*w-scaling*d*d
        c1 = scaling*(d*(1-2*b)+(1/p-1)*a*hmax)-w*w
        c0 = scaling*b*(1-b)+.25*w*w
        candidates = [0.,1.]
        if c2<0:
            candidates.append(np.clip(-c1/(2*c2),0.,1.))
        return max(c2*u*u+c1*u+c0 for u in candidates)
    upper = minimize_scalar(risk_upper,bounds=(0.,1.),method='bounded')
    np.testing.assert_allclose([likelihood(opt.x[0],opt.x[2]).sum(),
                                likelihood(opt.x[1],opt.x[3]).sum()],1.,atol=2e-13)
    return dict(lower=risk(opt.x),upper=float(upper.fun),prior_points=opt.x.tolist(),
                upper_estimator_shrink=float(upper.x),multinomial_support=len(counts))


def exact_curves():
    n,a,b,h = 32,.98,.12,.9
    u = np.linspace(.01,.99,100)
    p = np.geomspace(.01,1.,100)
    sweep = np.array([finite_cost(n,x,h,a,b,.12) for x in u])
    rates = np.array([signal_components(x,h,a,b) for x in u])
    s,sup,psi,d = rates.T
    ht = (s*(1-s)+(1/.12-1)*sup)/(n*d*d)
    cr = (s*(1-s)+(1/.12-1)*sup*psi)/(n*d*d)
    worsts = np.array([worst(h,a,b,x,n) for x in p])
    hg = hg_verify(n,.8,h,a,b,.12)
    counter = finite_cost(n,.8,h,a,b,.12)
    assert abs(hg['mse']-counter[2])<1e-13 and abs(hg['bias'])<1e-13
    # A concrete finite-N counterexample at the same expected review count.
    eq_rate = counter[4]/(n*(1-(b+(a-b)*.8)+h*a*.8))
    ss,kk,pp,dd = signal_components(.8,h,a,b)
    matched_crlb = (ss*(1-ss)+(1/eq_rate-1)*kk*pp)/(n*dd**2)
    report = dict(N=n, alpha=a,beta=b,hmax=h,plot_xi=.12, example_u=.8,
                  ratio_of_worst_HT_to_CRLB=worst(h,a,b,.12,n)[0][1]/worst(h,a,b,.12,n)[1][1],
                  worst_at_xi_point=worst(h,a,b,.12,n),
                  hypergeom=hg, bernoulli_bias=float(counter[0]),bernoulli_mse=float(counter[1]),
                  m0_probability=float(counter[3]), wor_expected_reviews=float(counter[4]),
                  bern_expected_reviews=float(counter[5]), equal_review_bernoulli_xi=float(eq_rate),
                  equal_review_crlb=float(matched_crlb), finite_minimax=finite_minimax_bounds(n,a,b,h,.12))
    return report,dict(finite_u=u, finite_p=p, finite_risk=sweep, ht=ht,crlb=cr,psi=psi,worsts=worsts)


def components(u, h, a, b):
    s, sup, psi, d = signal_components(u,h,a,b)
    r, At, v0, v1 = truth_components(u,h,a,b)
    if d<=0:
        signal = [(np.inf,np.inf)]*2
    else:
        base = s*(1-s)/d**2
        ht = sup/d**2
        cr = ht*psi
        signal = [(base-ht,ht),(base-cr,cr)]
    return signal, (At,np.array([(1-r)*v0,r*v1]),np.array([1-r,r]))


def signal_joint(A, C, cbase, cost, lower):
    if not np.isfinite(A) or lower>1:
        return np.inf, np.nan
    lo = max(lower,1e-10)
    p = np.clip(np.sqrt(cbase*C/(cost*A)),lo,1.) if A>0 else 1.
    return (cbase+cost*p)*(A+C/p), p


def truth_joint(A, C, cost, cbase, deterrence=None):
    # At each total review spend, the capped Neyman vector is the conditional optimum.
    # Without E2, enumerate the stationary point for each capped regime.
    informative = C>0
    if informative.sum()==1:
        i = np.flatnonzero(informative)[0]
        j = 1-i
        if deterrence is None or deterrence[0][j]==0:
            lower = 0. if deterrence is None else deterrence[1]/deterrence[0][i]
            value,rate = signal_joint(A,C[i],cbase,cost[i],lower)
            p = np.zeros(2)
            p[i] = rate
            return value,p
        # Deterministic strata can still supply sanctions through costly review.
        g, need = deterrence
        lo = max(1e-10,(need-g[j])/g[i]); hi = 1.
        def policy(x):
            pp = np.zeros(2)
            pp[i] = x
            pp[j] = max(0.,(need-g[i]*x)/g[j])
            return pp
        score = lambda x: (cbase+cost@policy(x))*(A+C[i]/x)
        fit = minimize_scalar(score,bounds=(lo,hi),method='bounded')
        best = min((lo,fit.x,hi),key=score)
        return score(best),policy(best)
    ratio = np.sqrt(C/cost)
    if deterrence is None:
        knots = np.sort(1/ratio)
        candidates = [np.minimum(t*ratio,1.) for t in knots]
        for active in (np.zeros(2,dtype=bool),1/ratio<=knots[0]):
            offset = (cbase+cost[active].sum())/(A+C[active].sum()) if A+C[active].sum()>0 else np.inf
            candidates.append(np.minimum(np.sqrt(offset)*ratio,1.))
        obj = [(cbase+cost@p)*(A+C@(1/p)) for p in candidates]
        i = np.argmin(obj)
        return obj[i],candidates[i]
    g, need = deterrence
    obj = lambda p: (cbase+cost@p)*(A+C@(1/p))
    _, unc = truth_joint(A,C,cost,cbase)
    if g@unc>=need:
        return obj(unc),unc
    if need>g.sum():
        return np.inf,np.array([np.nan,np.nan])
    lo = max(1e-10,(need-g[1])/g[0]); hi = min(1.,(need-g[1]*1e-10)/g[0])
    pair = lambda x: np.array([x,(need-g[0]*x)/g[1]])
    # Check the boundary and both p_i=1 edges. The unconstrained optimum was infeasible.
    result = minimize_scalar(lambda x: obj(pair(x)),bounds=(lo,hi),method='bounded',
                             options={'xatol':1e-12})
    candidates = [pair(lo),pair(hi),pair(result.x)]
    for i in (0,1):
        j = 1-i
        p = np.ones(2)
        lower = max(1e-10,(need-g[i])/g[j])
        p[j] = np.clip(np.sqrt((cbase+cost[i])*C[j]/(cost[j]*(A+C[i]))),lower,1.)
        candidates.append(p)
    obj = [obj(p) for p in candidates]
    idx = np.argmin(obj)
    return obj[idx],candidates[idx]


def fixed_n_truth(A, C, cost, cbase, g, need, V, n=32):
    remaining = n*V-A
    if remaining<C.sum() or need>g.sum():
        return np.nan,np.full(2,np.nan)
    # For each p0 take the smallest admissible p1. The upper envelope is convex in p0.
    lo = max(C[0]/(remaining-C[1]),(need-g[1])/g[0],1e-10)
    def pair(x):
        return np.array([x,max(C[1]/(remaining-C[0]/x),(need-g[0]*x)/g[1])])
    obj = lambda x: cost@pair(x)
    optimum = minimize_scalar(obj,bounds=(lo,1.),method='bounded',options={'xatol':1e-12})
    p = pair(min((lo,optimum.x,1.),key=obj))
    return n*(cbase+cost@p),p


def welfare_budget(value, rate1, budget_at_rate, base, rebate, cap):
    """Minimize cost over feasible positive-stratum review rates when welfare binds."""
    if value+base-rebate*rate1<=cap:
        return value
    if value+base-rebate>cap:
        return np.nan
    def excess(rate):
        return budget_at_rate(rate)+base-rebate*rate-cap
    low, high = max(0.,rate1),1.
    grid = np.linspace(low,high,65)
    vals = [excess(x) for x in grid]
    points = [float(x) for x,y in zip(grid,vals) if y<=0]
    for lo,hi,yl,yh in zip(grid[:-1],grid[1:],vals[:-1],vals[1:]):
        if (yl<0<yh or yh<0<yl) and np.isfinite([yl,yh]).all():
            points.append(brentq(excess,lo,hi))
    if not points:
        possible = minimize_scalar(excess,bounds=(low,high),method='bounded')
        if possible.fun>0:
            return np.nan
        points.append(possible.x)
    l,h = min(points),max(points)
    best = min(points,key=budget_at_rate)
    if l<h:
        opt = minimize_scalar(budget_at_rate,bounds=(l,h),method='bounded')
        if excess(opt.x)<=1e-10 and opt.fun<budget_at_rate(best):
            best=opt.x
    return budget_at_rate(best)


def governed_truth(A,C,cost,cbase,g,need,V,base,rebate,cap,n=None):
    if n is None:
        value, p = truth_joint(A,C,cost,cbase,(g,need))
        value /= V
    else:
        value, p = fixed_n_truth(A,C,cost,cbase,g,need,V,n)
    if not np.isfinite(value):
        return np.nan
    def budget_at(r):
        if not r and C[1]>0:
            return np.inf
        intercept = A+(C[1]/r if r else 0.)
        low0 = max(1e-10,(need-g[1]*r)/g[0])
        if n is None:
            q = max(low0,min(1.,np.sqrt((cbase+cost[1]*r)*C[0]/(cost[0]*intercept))))
            return (cbase+cost[0]*q+cost[1]*r)*(intercept+C[0]/q)/V if q<=1 else np.inf
        delta = n*V-intercept
        if delta<=0:
            return np.inf
        q=max(low0,C[0]/delta)
        return n*(cbase+cost[0]*q+cost[1]*r) if q<=1 else np.inf
    return welfare_budget(value,p[1],budget_at,base,rebate,cap)


def empirical_acquisition(scores, roc, bridge):
    p = bridge['parameters']
    u,h,F,mu = .75,.8,3.,.48
    N=32
    signal_cost = p['c_xi']
    cbase = p['Cg']+p['Sa']*(1-h)
    ratio, V_ref, loss_cap = 2.,.03,20.
    gammas = np.linspace(0.,.99,100)
    V = np.geomspace(.001,.25,140)
    arrays = dict(acquisition_gammas=gammas,acquisition_V=V)
    report = {'u':u,'h':h,'N_fixed':N,'F':F,'mu_fp':mu,'c_base':cbase,'c_sig':signal_cost,
              'c_truth_ratio':ratio,'V_reference':V_ref,'loss_cap':loss_cap,
              'welfare_status':'Static reference-state loss envelope for the declared calibration',
              'detectors':{}}
    for detector in DETECTORS:
        det, attack = detector.split('__')
        threshold = roc['comparators'][det]['clean']['at_fpr_le_1pct']['threshold']
        D = [mix_rates(scores,detector,threshold,g) for g in gammas]
        rows = []
        for a,b,at,mixneg in D:
            sig, (At,Ct,weights) = components(u,h,a,b)
            costS = signal_cost*weights[0]
            costT = ratio*signal_cost*weights
            floor = max(0.,(p['Cw']/F-a*(1-h)+b)/(a*h))
            g = np.array([1-a*(1-h),b]); need = p['Cw']/F-a*(1-h)+b
            kernel = [signal_joint(A,C,cbase,costS,floor) for A,C in sig]
            jt, pt = truth_joint(At,Ct,costT,cbase,(g,need))
            bs = [k[0]/V_ref for k in kernel]+[jt/V_ref]
            rebate = mu*b*(1-u)*F**2/8
            loss = 2.6*u+p['Cw']*(1-u)+rebate
            gov = [val if val+loss<=loss_cap else np.nan for val in bs[:2]]
            gov.append(governed_truth(At,Ct,costT,cbase,g,need,V_ref,loss,rebate,loss_cap))
            rows.append([a,b,at,mixneg,floor,*bs,kernel[0][1],kernel[1][1],*pt,*gov])
        ar = np.asarray(rows)
        arrays['acquisition_gamma__'+detector] = ar
        a,b,_,_ = mix_rates(scores,detector,threshold,.8)
        sig, (At,Ct,weights) = components(u,h,a,b)
        costS=signal_cost*weights[0]
        costT=ratio*signal_cost*weights
        floor=max(0.,(p['Cw']/F-a*(1-h)+b)/(a*h))
        g=np.array([1-a*(1-h),b]); need = p['Cw']/F-a*(1-h)+b
        truth_J, truth_p = truth_joint(At,Ct,costT,cbase,(g,need))
        rebate = mu*b*(1-u)*F**2/8
        base_loss = 2.6*u+p['Cw']*(1-u)+rebate
        curve = []
        for target in V:
            candidates = [(max(floor,C/(N*target-A)),A+C) if N*target>A else (np.inf,A+C)
                          for A,C in sig]
            Bt, pt = fixed_n_truth(At,Ct,costT,cbase,g,need,target)
            fixed = [N*(cbase+costS*xi) if xi<=1. and N*(cbase+costS*xi)+base_loss<=loss_cap
                     else np.nan for xi,_ in candidates]
            truth_fixed = governed_truth(At,Ct,costT,cbase,g,need,target,base_loss,rebate,loss_cap,n=N)
            joint = [signal_joint(A,C,cbase,costS,floor)[0]/target for A,C in sig]+[truth_J/target]
            governed = [j if j+base_loss<=loss_cap else np.nan for j in joint[:2]]
            governed.append(governed_truth(At,Ct,costT,cbase,g,need,target,base_loss,rebate,loss_cap))
            curve.append([*fixed,truth_fixed,*[xi if xi<=1 else np.nan for xi,_ in candidates],*pt,*joint,*governed])
        arrays['acquisition_fixed__'+detector]=np.array(curve)
        diff=np.diff((ar[:,7]<ar[:,6]).astype(int))
        report['detectors'][detector] = dict(threshold=threshold,switch_brackets=[
            [float(gammas[i]),float(gammas[i+1])] for i in np.flatnonzero(diff)],
            fixed_n_precision_floor=[float((A+C)/N) for A,C in sig]+[float((At+Ct.sum())/N)],
            initial_gap=float(ar[0,0]-ar[0,1]),final_gap=float(ar[-1,0]-ar[-1,1]))
    gap = np.linspace(.015,.985,140)
    costs = np.geomspace(.3,16.,120)
    surface = np.empty((len(costs),len(gap)))
    for j,d in enumerate(gap):
        sig,(At,Ct,w)=components(u,h,.99,.99-d)
        bs = signal_joint(*sig[1],cbase,signal_cost*w[0],0.)[0]
        for i,ratio in enumerate(costs):
            bt=truth_joint(At,Ct,ratio*signal_cost*w,cbase)[0]
            surface[i,j]=np.log2(bt/bs)
    arrays.update(acquisition_gap=gap,acquisition_cost_ratio=costs,acquisition_surface=surface)
    report['gamma_fields']=['alpha','beta','attacked_positive_hit_rate','mixed_negative_hit_rate',
                            'xi_E2','B_HT','B_Signal','B_Truth','xi_HT','xi_Signal','xi0_Truth','xi1_Truth',
                            'B_HT_governed','B_Signal_governed','B_Truth_governed']
    report['fixed_fields']=['fixed_HT_governed','fixed_Signal_governed','fixed_Truth_governed',
                            'fixed_xi_HT','fixed_xi_Signal','fixed_xi0_Truth','fixed_xi1_Truth',
                            'joint_HT_E2','joint_Signal_E2','joint_Truth_E2',
                            'joint_HT_governed','joint_Signal_governed','joint_Truth_governed']
    return report,arrays


def honest_filter():
    """At an interior honest-core equilibrium, the deficit gradient is -1."""
    s, tau, A, B, G = sp.symbols('s tau_f A_w B_w G_x', positive=True)
    J = sp.Matrix([[0,-A,0],[B,0,G],[0,-1/tau,-1/tau]])
    P = s**3+s**2/tau+(A*B+G/tau)*s+A*B/tau
    coefficients = sp.Poly(P,s).all_coeffs()
    H2 = sp.factor(coefficients[1]*coefficients[2]-coefficients[3])
    assert sp.expand((s*sp.eye(3)-J).det()-P)==0 and H2==G/tau**2
    return dict(jacobian=str(J), polynomial=str(P), H2=str(H2),
                coefficient_residual='0', hurwitz_residual='0')


def ledger_gaps():
    """Frozen §4.3 payoff differences restricted to x_c=y=0."""
    w,x,z,q,k = sp.symbols('w x z q k', real=True)
    p = dict(zip(LEDGER_KEYS,sp.symbols(' '.join(LEDGER_KEYS),real=True)))
    (a,b,eta,rho,xi,F0,ac0,dw,etac,nuw,nuc,Fc0,Ga,phi,Mg,Lg,Cg,
     review_cost,regfp,Cw,Sa,Ra,b0,bw,bc_bribe,Fa0,ga) = p.values()
    e = rho+(1-rho)*w
    h,hc = eta*(1-z),etac*(1-z)
    ac = ac0+dw*x
    sup = (1-x)*a*eta+ac*etac
    fine = F0+k*q
    aw = a*((1-rho)*(1-h)+xi*h)
    ac_gain = ac*((1-rho)*(1-hc)+xi*hc)
    gov = ((1-x)*aw*nuw*fine+ac_gain*nuc*Fc0+(1-z)*xi*sup*Ga
           +phi*(Mg-Lg)-Cg-xi*review_cost-x*b*(1-rho)*regfp)
    delta = a*(e*(1-h)+w*xi*h)-b*e
    audit = Sa+Ra-b0-bw*(1-x)*a*eta-bc_bribe*ac*etac+w*xi*(Fa0+ga*(1-w)**2)*sup
    return (w,x,z,q,k),p,sp.Matrix([gov,delta*fine-Cw,audit]),a*(1-h)*(1-x)+b*x


def ledger_cuda_source():
    """Generate the GPU drift from the same symbolic ledger as the Jacobian."""
    _, p, gaps, _ = ledger_gaps()
    decls = ' '.join(f'const double {symbol}=p[{i}];' for i,symbol in enumerate(p.values()))
    updates = ' '.join(f'g[{i}]={sp.ccode(expr)};' for i,expr in enumerate(gaps))
    return ('__device__ void ledger(double w, double x, double z, double q, double k, '
            f'const double* p, double* g) {{ {decls} {updates} }}\n')


def filter_ledger_calibration():
    """Calibrate a matched interior/boundary pair and retain the frozen stress witness."""
    frozen = json.loads(FROZEN_T2.read_text(encoding='utf-8'))
    ex = frozen['full_ledger']['3']['examples']['report_unstable_truth_stable']
    witness = json.loads(Path(__file__).with_name('t2_ledger_calibration.json').read_text(encoding='utf-8'))
    coords, symbols, gaps, report = ledger_gaps()
    w,x,z,q,k = coords
    active = sp.Matrix([w,x,z])
    drift = sp.diag(*(v*(1-v) for v in active))*gaps
    derivatives = drift.jacobian([w,x,z,q])
    frozen_payoffs = runpy.run_path(str(FROZEN_LEDGER))['payoffs']
    evaluate = sp.lambdify([*coords,*symbols.values()],gaps,'numpy',cse=True)
    profiles = {}
    designs = [('endogenous_w',witness,witness['state'],[0,1,2]),
               ('w_equals_1',witness,[1,*witness['state'][1:]],[1,2]),
               ('frozen_stress_witness',ex,[ex['state'][i] for i in (0,1,4)],[0,1,2])]
    for name, source, state, dims in designs:
        state = list(map(lambda v:sp.Rational(str(v)),state))
        pp = {key:sp.Rational(str(source['params'][key])) for key in LEDGER_KEYS}
        w0 = state[0]
        at = dict(zip(coords[:4],[w0,*state[1:],sp.S.Zero]))
        # Use exact equilibrium constants from the declared decimal reference state.
        keys = ('Cg','Cw','b0')
        offsets = gaps.subs(at).subs({symbols[key]:0 if key in keys else val for key,val in pp.items()})
        pp.update(zip(keys,offsets))
        sub = {symbols[key]:val for key,val in pp.items()}
        assert gaps.subs(at).subs(sub)==sp.zeros(3,1)
        local = derivatives.subs(at).subs(sub)
        A = local.extract(dims,dims)
        g = local.extract(dims,[3])
        ell_report = sp.Matrix([[report.diff(active[i]).subs(at).subs(sub) for i in dims]])
        ell_deficit = sp.Matrix([[-int(i==1) for i in dims]])
        lcrit = -ell_deficit[0,dims.index(1)]/(ell_report[0,dims.index(1)]-ell_deficit[0,dims.index(1)])
        R0 = report.subs(at).subs(sub)
        check = np.asarray([[float(w0),float(state[1]),float(state[2])], [.63,.41,.29],[.82,.71,.46]])
        vals = [float(pp[key]) for key in LEDGER_KEYS]
        ref_params = ex['params']|dict(zip(LEDGER_KEYS,vals))|{'k':4.}
        xr = check[:,1]
        observations = np.stack([check[:,0],xr,np.zeros(len(check)),np.zeros(len(check)),check[:,2]],axis=1)
        direct = frozen_payoffs(observations,ref_params,'truth')[:,[0,1,4]]
        test = evaluate(*check.T,ref_params['xref']-xr,4.,*vals)[:,0,:].T
        np.testing.assert_allclose(test,direct,atol=5e-14,rtol=0)
        frozen_error = None
        if name=='frozen_stress_witness':
            frozen_j = np.array(ex['J'])[np.ix_([0,1,4],[0,1,4])]
            recalc = A+g.subs(k,sp.Rational(str(ex['params']['k'])))*ell_report
            np.testing.assert_allclose(np.asarray(recalc,dtype=float),frozen_j,atol=4e-14,rtol=0)
            frozen_error = float(np.max(np.abs(np.asarray(recalc,dtype=float)-frozen_j)))
        profiles[name] = dict(A=A,g=g,k=k,deficit=ell_deficit,report=ell_report,lcrit=lcrit,
                              state=list(map(float,[w0,*state[1:]])),params={key:float(val) for key,val in pp.items()},
                              report_ref=float(R0), equilibrium_residual='0',
                              payoff_max_error=float(np.max(np.abs(test-direct))),
                              frozen_report_jacobian_max_error=frozen_error,
                              lambda_fraction=sp.Rational(str(source.get('lambda_fraction',.96))))
    return profiles


def ledger_matrix(profile, gain, tau, shrink):
    A = np.asarray(profile['A'],dtype=float)
    g = np.asarray(profile['g'].subs(profile['k'],gain),dtype=float)
    ell = np.asarray((1-shrink)*profile['deficit']+shrink*profile['report'],dtype=float)
    if tau==0:
        return A+g@ell
    return np.block([[A,g],[ell/tau,np.array([[-1/tau]])]])


def ledger_hopf_threshold(profile, gain, shrink):
    """Solve the exact rational polynomial in r=1/tau and qualify all positive roots."""
    r,s = sp.symbols('r s',real=True)
    A = profile['A']
    g = profile['g'].subs(profile['k'],gain)
    ell = (1-shrink)*profile['deficit']+shrink*profile['report']
    M = A.row_join(g).col_join((r*ell).row_join(sp.Matrix([[-r]])))
    c = M.charpoly(s).all_coeffs()
    H2 = sp.factor(c[1]*c[2]-c[3])
    H = H2 if len(c)==4 else sp.factor(c[3]*H2-c[1]**2*c[4])
    exact_matrix = s*sp.eye(A.rows)-A
    identity = (s+r)*exact_matrix.det()-r*(ell*exact_matrix.adjugate()*g)[0]
    polynomial = sum(v*s**(len(c)-1-i) for i,v in enumerate(c))
    assert sp.expand(polynomial-identity)==0
    roots = sp.Poly(H,r).intervals(eps=sp.Rational(1,10**30),inf=0)
    positive = []
    for (lo,hi),multiplicity in roots:
        if hi<=0:
            continue
        ri = (lo+hi)/2
        tau = float(1/ri)
        cv = np.array([float(v.subs(r,ri)) for v in c[1:]])
        mat = ledger_matrix(profile,gain,tau,float(shrink))
        eigen = np.linalg.eigvals(mat)
        omega = np.sqrt(cv[2]/cv[0]) if min(cv)>0 else None
        ev = eigen[np.argmax(eigen.real) if omega is None else np.argmin(abs(eigen-1j*omega))]
        crossing = None if omega is None else float(sp.re((r**2*sp.diff(polynomial,r)/
                                                          sp.diff(polynomial,s)).subs({r:ri,s:sp.I*omega}).evalf()))
        margin = float(H2.subs(r,ri)) if len(c)==5 else None
        qualified = bool(omega is not None and (margin is None or margin>0) and
                         abs(ev.real)<1e-8 and eigen.real.max()<1e-8 and abs(crossing)>1e-10)
        positive.append(dict(tau=tau, reciprocal_root_interval=[str(lo),str(hi)], multiplicity=multiplicity,
                             polynomial_residual=float(H.subs(r,ri)), H2_at_root=margin,
                             coefficients=cv.tolist(), frequency=None if omega is None else float(omega),
                             eigen_crossing_real=float(ev.real), transversality=crossing, qualified=qualified))
    return dict(coefficients=[str(v) for v in c], hurwitz_polynomial=str(H),
                block_determinant_residual='0', positive_roots=sorted(positive,key=lambda row:row['tau']),
                tau_zero_abscissa=float(np.linalg.eigvals(ledger_matrix(profile,gain,0.,float(shrink))).real.max()))


def zero_filter_stability_limit(profile, gain):
    """First Hurwitz boundary in report weight when starting at an unbiased filter."""
    lam = sp.Symbol('lambda',real=True)
    ell = (1-lam)*profile['deficit']+lam*profile['report']
    closed = profile['A']+profile['g'].subs(profile['k'],gain)*ell
    c = closed.charpoly().all_coeffs()
    H = [c[1],c[-1]]
    if len(c)==4:
        H.append(c[1]*c[2]-c[3])
    if any(h.subs(lam,0)<=0 for h in H):
        return None
    roots = [float((a+b)/2) for h in H for (a,b),_ in
             sp.Poly(h,lam).intervals(eps=sp.Rational(1,10**20),inf=0,sup=1) if b>0]
    return min(roots,default=None)


def endogenous_filter():
    result, arrays = {'honest_3d':honest_filter(),'profiles':{}}, {}
    for name,p in filter_ledger_calibration().items():
        shrink = p['lambda_fraction']*p['lcrit']
        gains = np.linspace(2.,8.,61)
        scan_gains = (2,4,8)
        biased = {str(g):ledger_hopf_threshold(p,g,shrink) for g in scan_gains}
        unbiased = {str(g):ledger_hopf_threshold(p,g,sp.S.Zero) for g in scan_gains}
        taus = np.geomspace(.05,1800.,121)
        shape = (len(taus),len(gains),p['A'].rows+1,p['A'].rows+1)
        matrices = np.broadcast_to(ledger_matrix(p,1.,1.,0.),shape).copy()
        matrices[:,:,:-1,-1] *= gains[None,:,None]
        matrices[:,:,-1] /= taus[:,None,None]
        stable_surface = np.linalg.eigvals(matrices).real.max(axis=-1)
        arrays.update({f'ledger_unbiased_surface__{name}':stable_surface,
                       f'ledger_unbiased_tau__{name}':taus,f'ledger_gain__{name}':gains})
        result['profiles'][name] = dict(state=p['state'],params=p['params'],report_ref=p['report_ref'],
                                        equilibrium_residual=p['equilibrium_residual'],
                                        payoff_max_error=p['payoff_max_error'],
                                        frozen_report_jacobian_max_error=p['frozen_report_jacobian_max_error'],
                                        lambda_crit=float(p['lcrit']), lambda_scan=float(shrink),
                                        zero_filter_lambda_crit={str(g):zero_filter_stability_limit(p,g) for g in scan_gains},
                                        biased=biased,unbiased=unbiased,
                                        unbiased_scan=dict(shape=list(stable_surface.shape),
                                            k=[float(gains.min()),float(gains.max())],tau=[float(taus.min()),float(taus.max())],
                                            abscissa_min=float(stable_surface.min()),abscissa_max=float(stable_surface.max()),
                                            unstable_points=int(np.sum(stable_surface>1e-10)),
                                            marginal_points=int(np.sum(np.abs(stable_surface)<=1e-10))))
    return result,arrays


if __name__=='__main__':
    report = symbolic()
    report['finite_samples'],arrays = exact_curves()
    report['endogenous_filter'], ledger_arrays = endogenous_filter()
    arrays.update(ledger_arrays)
    write_json(OUT/'t2_theory_results.json',report)
    np.savez_compressed(OUT/'t2_theory_arrays.npz',**arrays)
    print(f"{len(report['zero_residuals'])} symbolic zero residual groups")
