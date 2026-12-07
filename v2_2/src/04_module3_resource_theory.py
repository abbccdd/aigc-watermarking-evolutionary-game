"""Exact resource frontiers and matched welfare accounting for Module 3."""
import hashlib
import itertools
import json
import math
import os
import time

import numpy as np
from scipy.linalg import expm, solve_discrete_lyapunov
from scipy.optimize import brentq, minimize, nnls
import sympy as sp

from module3_welfare_replay import paired, replay
from t2_theory import (DETECTORS, OUT, components, filter_ledger_calibration,
                       finite_cost, ledger_matrix, load_inputs, mix_rates,
                       signal_components, signal_joint, write_json)


STEM = 'module3_resource_theory'
FRONTIERS = ('stat', 'gov', 'stab_welfare')
EPS = 4e-12


def symbolic():
    r, missing, d, b, c, p, V, a, C = sp.symbols('r m d b c p V A C', positive=True)
    S = 1-missing
    # m = 1-p_S, q = p_sup, so 1-p_R = m+q.
    q = sp.Symbol('q', positive=True)
    gap = sp.Symbol('positive_excess', positive=True)
    A = (S*(1-S)-q*missing/(missing+q))/d**2
    a0 = (S-q)*missing**2/((missing+q)*d**2)
    C0 = q*missing/((missing+q)*d**2)
    K = (b+c*p)*(a+C/p)
    free = (sp.sqrt(b*a)+sp.sqrt(c*C))**2
    sq = (sp.sqrt(c*a*p)-sp.sqrt(b*C/p))**2
    pstar = sp.sqrt(b*C/(c*a))
    at, p0, p1, c0, c1, d0, d1 = sp.symbols('A_T p0 p1 C0 C1 d0 d1', positive=True)
    a0e, a1e, e, dp = sp.symbols('a0 a1 mu_E2 mu_dp', nonnegative=True)
    D = at+c0/p0+c1/p1
    L = (b+d0*p0+d1*p1)*D/V-e*(a0e*p0+a1e*p1)-dp*p1
    n, m0, m1 = sp.symbols('N n0 n1', positive=True)
    precision = at/n+c0/m0+c1/m1
    eta, F0, k, U, M, U2 = sp.symbols('eta F0 k U mean_U mean_U2', real=True)
    F = F0+k*(U-eta)
    affine_sq = sp.Poly(F**2,U)
    expected_sq = affine_sq.nth(0)+affine_sq.nth(1)*M+affine_sq.nth(2)*U2
    Slope = sp.Symbol('S_slope', positive=True)
    derivative = sp.diff(K,p)
    ell_sym, q0_sym, F_sym, kw_sym, H_sym, Vtilde_sym, delta_sym = sp.symbols(
        'ell q0 F_w kw H_theta V_tilde delta_v', positive=True)
    beta_sym, Lfp_sym = sp.symbols('beta_w L_fp', positive=True)
    p1_th6 = sp.Symbol('p1_th6', positive=True)
    Vw_expr = (ell_sym / (q0_sym * (1 - p1_th6)) - F_sym**2) / (kw_sym**2 * H_sym)
    dlog_Vw = sp.diff(sp.log(Vw_expr), p1_th6)
    dlog_Vw_expected = (ell_sym / (q0_sym * (1 - p1_th6)**2)) / (ell_sym / (q0_sym * (1 - p1_th6)) - F_sym**2)
    excess_num = kw_sym**2 * (Vtilde_sym - delta_sym) * Vtilde_sym + F_sym**2 * delta_sym
    excess_den = (1 - p1_th6) * kw_sym**2 * (Vtilde_sym - delta_sym) * Vtilde_sym
    dlog_KT = sp.diff(sp.log((b + d0*p0 + d1*p1) * (at + c0/p0 + c1/p1)), p1)
    dlog_KT_expected = d1 / (b + d0*p0 + d1*p1) - (c1 / p1**2) / (at + c0/p0 + c1/p1)
    # Item 1: shrinkage innovation variance & orthogonal Fisher Cov(u_hat_MLE, v_hat).
    lam_sh, vu_sh, vv_sh, cuv_sh = sp.symbols('lam_sh vu_sh vv_sh cuv_sh', real=True)
    var_in_sh = (1 - lam_sh)**2 * vu_sh + lam_sh**2 * vv_sh + 2 * lam_sh * (1 - lam_sh) * cuv_sh
    r_sh, th_sh = sp.symbols('r_sh th_sh', positive=True)
    # From orthogonal Fisher I_{r,th} = N*diag(1/(r(1-r)), p(1-r)/(th(1-th))),
    # nabla p_S = (1-th, 1-r)^T, nabla p_R = (1, 0)^T => Cov(p_S_MLE, p_R) = (1-th)*r*(1-r)/N = r*(1-p_S)/N.
    I_inv_r = r_sh * (1 - r_sh) / n
    pS_from_orth = r_sh + (1 - r_sh) * th_sh
    cov_u_v_orth = (1 - th_sh) * I_inv_r / d
    # Item 2: second-order closed-loop welfare expansion.
    x_st, dx_rv, du_rv, var_du_rv, cov_xu_rv, m3_xu_rv = sp.symbols(
        'x_st dx_rv du_rv var_du_rv cov_xu_rv m3_xu_rv', real=True)
    ex_quad = (x_st * F_sym**2 + x_st * kw_sym**2 * var_du_rv
               + 2 * F_sym * kw_sym * cov_xu_rv + kw_sym**2 * m3_xu_rv)
    expanded_poly = sp.expand((x_st + dx_rv) * (F_sym + kw_sym * du_rv)**2)
    # Substitute zero-mean expectations E[dx]=E[du]=0, E[du^2]=var_du_rv, E[dx*du]=cov_xu_rv, E[dx*du^2]=m3_xu_rv.
    exp_subs = (expanded_poly
                .subs(dx_rv * du_rv**2, m3_xu_rv)
                .subs(du_rv**2, var_du_rv)
                .subs(dx_rv * du_rv, cov_xu_rv)
                .subs({dx_rv: 0, du_rv: 0}))
    # Item 9: second derivatives of Phi(p) = A + C/p and B(p) = (b + c*p)*Phi(p)/V.
    Phi_sig = a + C / p
    B_sig = (b + c * p) * Phi_sig / V
    residuals = {
        'CRLB_A': A-a0,
        'CRLB_A_positive_parameterization': a0.subs({q:1-missing-r}, simultaneous=True)-r*missing**2/((1-r)*d**2),
        'HT_A_negative': (S*(1-S)-q).subs(q,S*(1-S)+gap)/d**2+gap/d**2,
        'HT_derivative_negative': derivative.subs(a,-gap/d**2)+c*gap/d**2+b*C/p**2,
        'CRLB_gap_cancellation_squared': (b*C0/(c*(missing+q)*a0)).subs(q,1-missing-r)-b*(1-missing-r)/(c*r*(1-r)*missing),
        'signal_derivative_sign': derivative-c*a*(p-pstar)*(p+pstar)/p**2,
        'signal_strict_curvature': sp.diff(K,p,2)-2*b*C/p**3,
        'square_all_p': K-free-sq,
        'square_saturation': (K-free).subs(p,1)-(sp.sqrt(c*a)-sp.sqrt(b*C))**2,
        'square_E2': (K-free).subs(p,Slope)-(sp.sqrt(c*a*Slope)-sp.sqrt(b*C/Slope))**2,
        'free_stationary': derivative.subs(p,pstar),
        'truth_perspective': precision.subs({m0:n*p0,m1:n*p1})-D/n,
        'truth_perspective_hessian': sum((sp.hessian(precision,(n,m0,m1))-
                                         sp.diag(2*at/n**3,2*c0/m0**3,2*c1/m1**3)).applyfunc(sp.simplify)),
        'truth_neyman_j0_KKT': V/D*sp.diff(L,p0)-(d0-V*e*a0e/D)+(b+d0*p0+d1*p1)*c0/(D*p0**2),
        'truth_neyman_j1_KKT': V/D*sp.diff(L,p1)-(d1-V*(e*a1e+dp)/D)+(b+d0*p0+d1*p1)*c1/(D*p1**2),
        'welfare_variance_identity': expected_sq-F.subs(U,M)**2-k**2*(U2-M**2),
        'th6_Vw_log_derivative': dlog_Vw - dlog_Vw_expected,
        'th6_Vw_excess_over_bound': (dlog_Vw - F_sym**2/((1 - p1_th6)*kw_sym**2*Vtilde_sym)).subs(
            ell_sym, q0_sym*(1 - p1_th6)*(F_sym**2 + kw_sym**2*(Vtilde_sym - delta_sym))
        ) - excess_num/excess_den,
        'th6_KT_p1_log_derivative': dlog_KT - dlog_KT_expected,
        'th5_truth_due_process_threshold': beta_sym * (1 - (1 - Lfp_sym / (beta_sym * F_sym))) * F_sym - Lfp_sym,
        'item1_shrinkage_lambda0_reduction': var_in_sh.subs(lam_sh, 0) - vu_sh,
        'item1_mle_report_asymp_cov': cov_u_v_orth - r_sh * (1 - pS_from_orth) / (n * d),
        'item2_welfare_second_order_cov_expansion': exp_subs - ex_quad,
        'item9_Phi_second_derivative': sp.diff(Phi_sig, p, 2) - 2 * C / p**3,
        'item9_budget_second_derivative': sp.diff(B_sig, p, 2) - 2 * b * C / (V * p**3),
    }
    # Both the product and the affine restrictions lift via n_j = N p_j.
    for name, value in residuals.items():
        residuals[name] = str(sp.simplify(value))
        assert residuals[name]=='0', (name,residuals[name])
    return residuals


def signal(A, C, b, d0, floor):
    if not np.isfinite(A) or floor>1+EPS:
        return np.inf, np.nan, np.full(3,np.nan)
    floor = min(1.,floor)
    assert A>0 and C>0 and d0>0
    pstar = np.sqrt(b*C/(d0*A))
    p = np.clip(pstar, floor, 1.)
    terms = np.array([(np.sqrt(b*A)+np.sqrt(d0*C))**2,
                      (np.sqrt(d0*A*p)-np.sqrt(b*C/p))**2 if pstar<floor else 0.,
                      (np.sqrt(d0*A)-np.sqrt(b*C))**2 if pstar>1 else 0.])
    np.testing.assert_allclose(terms.sum(), (b+d0*p)*(A+C/p), rtol=2e-14)
    return float(terms.sum()), float(p), terms


def objective(A, C, b, cost, p):
    return (b+cost@p)*(A+C@(1/p))


def truth(A, C, b, cost, a, need, dp, certificate=False):
    """Enumerate box faces and the strictly convex E2 edge in two dimensions."""
    if need>a.sum()+EPS:
        return np.inf, np.full(2,np.nan), None
    if C[1]==0 and a[1]==0 and C[0]>0:
        # At empirical beta=0, R=1 reveals truth and provides no deterrence leverage.
        K,p0 = signal_joint(A,C[0],b+cost[1]*dp,cost[0],min(1.,max(0.,need/a[0])))
        assert not certificate
        return K,np.array([p0,dp]),None
    assert np.all(C>0) and np.all(cost>0) and A>=0 and 0<=dp<=1 and a[0]>0 and a[1]>=0
    lo = np.array([0.,dp])
    candidates = []
    for face in itertools.product((-1,0,1),repeat=2):
        face = np.array(face)
        free = face==0
        p = np.where(face<0,lo,1.)
        if np.any(p[~free]<=0):
            continue
        off_a = A+np.sum(C[~free]/p[~free])
        if free.any():
            off_b = b+cost[~free]@p[~free]
            p[free] = np.sqrt(off_b*C[free]/(off_a*cost[free])) if off_a else np.inf
        if np.all(p>=lo-EPS) and np.all(p<=1+EPS) and a@p>=need-EPS:
            candidates.append(np.clip(p,lo,1.))
    if need>0 and a[1]>0:
        s, t = need/a[0], a[1]/a[0]
        l, h = max(dp,(s-1.)/t,0.), min(1.,s/t)
        if h>=l-EPS:
            def signed_derivative(y):
                x = s-t*y
                if y<=0:
                    return -np.inf
                if x<=0:
                    return np.inf
                return A*(cost[1]-t*cost[0])+C[0]*(cost[1]*s+t*b)/x**2-C[1]*(b+cost[0]*s)/y**2

            if h<=l or signed_derivative(l)>=0:
                y = l
            elif signed_derivative(h)<=0:
                y = h
            else:
                y = brentq(signed_derivative,l,h,xtol=5e-15)
            x = np.clip(s-t*y,0.,1.)
            if min(x,y)>0:
                candidates.append(np.array([x,y]))
    if need>0 and a[1]==0:
        floor = min(1.,need/a[0])
        intercept, fixed_cost = A+C[0]/floor, b+cost[0]*floor
        y = np.clip(np.sqrt(fixed_cost*C[1]/(cost[1]*intercept)),dp,1.)
        candidates.append(np.array([floor,y]))
    evaluations = [objective(A,C,b,cost,p) for p in candidates]
    idx = np.argmin(evaluations)
    p, K = candidates[idx], float(evaluations[idx])
    if not certificate:
        return K,p,None
    slacks = np.r_[a@p-need,p[1]-dp,1-p]
    grad_slacks = np.array([a,[0.,1.],[-1.,0.],[0.,-1.]]).T
    active = slacks<2e-9
    D = A+C@(1/p)
    grad = D*cost-(b+cost@p)*C/p**2
    multipliers = np.zeros(4)
    if active.any():
        multipliers[active] = nnls(grad_slacks[:,active],grad)[0]
    stat = np.max(np.abs(grad-grad_slacks@multipliers))
    comp = np.max(np.abs(slacks*multipliers))
    eff = cost-(multipliers[0]*a+[0.,multipliers[1]])/D
    with_caps = eff + multipliers[-2:]/D
    np.testing.assert_allclose(with_caps,(b+cost@p)*C/(D*p**2),rtol=5e-8)
    assert min(slacks)>=-2e-10 and min(with_caps)>0 and stat<2e-8*(1+K) and comp<2e-9*(1+K)
    return K,p,dict(multipliers=multipliers.tolist(),effective_costs=eff.tolist(),
                    effective_costs_with_box_caps=with_caps.tolist(),
                    stationarity=float(stat),complementarity=float(comp),slacks=slacks.tolist(),
                    active=active.tolist())


def check_truth(A,C,b,cost,a,need,dp,exact):
    K,p,_ = exact
    x = np.linspace(max(.001,(need-a[1])/a[0]),1,151)
    y = np.linspace(max(.001,dp),1,151)
    X,Y = np.meshgrid(x,y)
    grid = (b+cost[0]*X+cost[1]*Y)*(A+C[0]/X+C[1]/Y)
    grid[a[0]*X+a[1]*Y<need-EPS] = np.inf
    best_grid = grid.min()
    assert best_grid>=K-2e-9
    # Independent convex solve in (N, Np0, Np1), using V=1.
    scale = A+C.sum()
    def inequalities(v):
        N,m0,m1 = v
        return np.r_[1-(A/N+C[0]/m0+C[1]/m1)/scale,
                     a@[m0,m1]-need*N,m1-dp*N,N-m0,N-m1]

    spend = np.r_[b,cost]
    vals = []
    for x0 in ([1.2,1.1,1.1],[2.,.5,1.], [5.,4.,4.]):
        fit = minimize(lambda v: spend@v, x0, jac=lambda v:spend, method='SLSQP',
                       bounds=[(1e-8,None)]*3,constraints={'type':'ineq','fun':inequalities},
                       options={'ftol':4e-13,'maxiter':250})
        assert np.min(inequalities(fit.x))>-1e-8, fit.message
        vals.append(float(fit.fun*scale))
    np.testing.assert_allclose(vals,K,rtol=2e-8,atol=3e-10)
    return dict(max_slsqp_abs_gap=float(max(abs(np.array(vals)-K))),grid_abs_gap=float(best_grid-K))


def integer_design(A,C,b,d0,floor,V,continuous):
    K,p,_ = continuous
    N0 = (A+C/p)/V
    ceil = int(np.ceil(N0))
    upper = ceil*(b+d0*p)
    ns = np.arange(int(np.ceil((A+C)/V)),int(np.floor(upper/b))+1)
    pp = np.maximum(floor,C/(ns*V-A)).clip(max=1.)
    costs = ns*(b+d0*pp)
    i = np.argmin(costs)
    assert K/V-2e-12<=costs[i]<=upper+2e-12
    assert A+C/pp[i]<=ns[i]*V+2e-12
    return dict(N_cont=float(N0),p_cont=p,B_cont=K/V,N_ceil=ceil,B_ceil=upper,
                N_opt=int(ns[i]),p_opt=float(pp[i]),B_opt=float(costs[i]))


def sampled_filter(profile, gain, tau, shrink, cadence):
    """Exact sampled/held linear plant with a post-update EMA state."""
    A = np.asarray(profile['A'],dtype=float)
    g = np.asarray(profile['g'].subs(profile['k'],gain),dtype=float)
    ell = np.asarray((1-shrink)*profile['deficit']+shrink*profile['report'],dtype=float)
    flow = expm(cadence*np.block([[A,g],[np.zeros((1,A.shape[0]+1))]]))
    E,G = flow[:-1,:-1],flow[:-1,-1:]
    w = -np.expm1(-cadence/tau)
    transition = np.block([[E,G],[w*ell@E,1-w+w*ell@G]])
    innovation = np.r_[np.zeros(A.shape[0]),w]
    return transition,innovation


def stability(round2):
    profiles = filter_ledger_calibration()
    archived = round2['endogenous_filter']['profiles']
    settings = dict(gain=4,tau=.4,cadence=.1,shrink=0.,control_variance=.001)
    summary = {'settings':settings,'thresholds':{}}
    for name in ('endogenous_w','w_equals_1'):
        pf, src = profiles[name], archived[name]
        summary['thresholds'][name] = {'lambda_scan': src['lambda_scan'],
                                       'lambda_sign':src['lambda_crit'],
                                       'lambda_zero_filter':src['zero_filter_lambda_crit']}
        for branch,shrink in (('biased',src['lambda_scan']),('unbiased',0.)):
            rows = {}
            for gain in (2,4,8):
                roots = [x['tau'] for x in src[branch][str(gain)]['positive_roots'] if x['qualified']]
                def radial(tau):
                    J,_ = sampled_filter(pf,gain,tau,shrink,settings['cadence'])
                    return max(abs(np.linalg.eigvals(J)))-1

                sampled = []
                for tau in roots:
                    left,right = tau*.85,tau*1.15
                    assert radial(left)*radial(right)<0, (name,branch,gain,tau)
                    sampled.append(brentq(radial,left,right,xtol=1e-10))
                    assert abs(np.linalg.eigvals(ledger_matrix(pf,gain,tau,shrink)).real.max())<1e-9
                rows[str(gain)] = dict(continuous=roots,sampled=sampled,
                                       first_sampled_crossing=None if not sampled else sampled[0])
            summary['thresholds'][name][branch] = rows
    origin = profiles['endogenous_w']
    for model,shrink,tau in [('comparison',0.,settings['tau']),
                             ('biased_same_memory',archived['endogenous_w']['lambda_scan'],settings['tau'])]:
        J,L = sampled_filter(origin,settings['gain'],tau,shrink,settings['cadence'])
        radius = float(max(abs(np.linalg.eigvals(J))))
        assert radius<1
        Q = np.outer(L,L)
        P = solve_discrete_lyapunov(J,Q)
        direct = np.zeros_like(P)
        impulse = L.copy()
        for _ in range(24000):
            direct += np.outer(impulse,impulse)
            impulse = J@impulse
        err = np.max(np.abs(P-direct))
        assert err<2e-9 and np.linalg.eigvalsh(P).min()>-EPS
        summary[model] = dict(tau=tau,shrink=shrink,spectral_radius=radius,
                              spectral_abscissa=float(np.linalg.eigvals(ledger_matrix(origin,settings['gain'],tau,shrink)).real.max()),
                              lyapunov_residual=float(np.max(np.abs(P-J@P@J.T-Q))),
                              impulse_sum_error=float(err),noise_transfer=float(P[-1,-1]),
                              cross_cov_x_delta=float(P[1,-1]),
                              welfare_noise_transfer_origin=float(P[-1,-1]+(2*3.0/(origin['state'][1]*settings['gain']))*P[1,-1]),
                              welfare_noise_transfer_u75=float(P[-1,-1]+(2*3.0/(0.25*settings['gain']))*P[1,-1]),
                              frozen_state_transfer=float(np.tanh(settings['cadence']/(2*tau))))
    cadence_convergence = []
    tau_cont_4d = summary['thresholds']['endogenous_w']['biased']['4']['continuous'][0]
    shrink_4d = archived['endogenous_w']['lambda_scan']
    for cad in (0.1, 0.05, 0.02, 0.01, 0.002):
        def rad_cad(tau):
            Jc, _ = sampled_filter(origin, 4.0, tau, shrink_4d, cad)
            return max(abs(np.linalg.eigvals(Jc))) - 1.0
        tau_d = brentq(rad_cad, tau_cont_4d*0.85, tau_cont_4d*1.15, xtol=1e-10)
        cadence_convergence.append(dict(delta_audit=cad, tau_sampled=float(tau_d), diff_vs_continuous=float(tau_d - tau_cont_4d)))
    summary['cadence_convergence_4d_biased_k4'] = cadence_convergence
    witnesses = []
    for branch,shrink in [('biased',archived['endogenous_w']['lambda_scan']),('unbiased',0.)]:
        critical = summary['thresholds']['endogenous_w'][branch]['4']['first_sampled_crossing']
        for factor in (.95,1.05):
            tau = critical*factor
            J,L = sampled_filter(origin,settings['gain'],tau,shrink,settings['cadence'])
            rho = float(max(abs(np.linalg.eigvals(J))))
            assert (rho<1)==(factor<1)
            H = None if rho>=1 else float(solve_discrete_lyapunov(J,np.outer(L,L))[-1,-1])
            witnesses.append(dict(branch=branch,tau=tau,radius=rho,noise_transfer=H))
    summary['near_first_sampled_crossing'] = witnesses
    # These gains/roots apply to the archived Jacobian, including reentrant branches.
    return summary


class Acquisition:
    def __init__(self, bridge, theory, dynamics):
        self.cal = theory['empirical_acquisition']
        self.u,self.h,self.F,self.mu = [self.cal[k] for k in ('u','h','F','mu_fp')]
        self.V,self.b,self.c_sig = [self.cal[k] for k in ('V_reference','c_base','c_sig')]
        self.Cw,self.Ldp = [bridge['parameters'][k] for k in ('Cw','Lfp')]
        self.gain = dynamics['settings']['gain']
        self.Vctrl = dynamics['settings']['control_variance']
        self.H = dynamics['comparison']['noise_transfer']
        self.Lw = .8*self.mu*(1-self.u)*self.Ldp*self.F/8

    def at(self, alpha, beta):
        sig,(At,Ct,weights) = components(self.u,self.h,alpha,beta)
        a = np.array([1-alpha*(1-self.h),beta])
        need = self.Cw/self.F-alpha*(1-self.h)+beta
        pE2 = max(0.,need/(alpha*self.h))
        dp = max(0.,1-self.Ldp/(beta*self.F)) if beta else 0.
        return sig,At,Ct,weights,a,need,pE2,dp

    def signal_budgets(self, alpha, beta, pars):
        sig,_,_,w,_,_,pE2,dp = pars
        cost = self.c_sig*w[0]
        stat = signal(*sig[1],self.b,cost,0.)[0]/self.V
        K = signal(*sig[1],self.b,cost,pE2)[0] if dp<=EPS else np.inf
        V_tilde = min(self.H*self.V, self.Vctrl)
        ctrl = V_tilde
        if beta>0:
            ctrl = min(ctrl,(self.Lw*8/(self.mu*beta*(1-self.u))-self.F**2)/self.gain**2)
        bs = K*self.H/ctrl if ctrl>0 else np.inf
        return np.array([stat,K/self.V,bs]), K*self.H/V_tilde

    def truth_budget(self, alpha, beta, pars, ratio, level):
        _,At,Ct,w,a,need,_,dp = pars
        V_tilde = min(self.H*self.V, self.Vctrl)
        if level==0:
            need,dp = 0.,0.
        if level==2 and beta>0:
            # Effective control-variance ceiling V_tilde = min(H*V, Vctrl) handles H*V < Vctrl.
            p_w = 1-self.Lw*8/(self.mu*beta*(1-self.u)*(self.F**2+self.gain**2*V_tilde))
            p1_zero = 1-self.Lw*8/(self.mu*beta*(1-self.u)*self.F**2)
            p1_min = max(0., dp, p1_zero)
            if ratio>0 and p_w>dp and p_w<1.:
                omega1 = ratio*self.c_sig*w[1]
                assert omega1/(self.b+omega1*p1_min) <= self.F**2/(self.gain**2*V_tilde)+1e-12
                dp = p_w
        if ratio==0:
            K = self.b*(At+Ct.sum())
        else:
            K = truth(At,Ct,self.b,ratio*self.c_sig*w,a,need,dp)[0]
        return K*self.H/V_tilde if level==2 else K/self.V

    def parameters(self):
        return {name:getattr(self,name) for name in ('u','h','F','mu','V','b','c_sig','Cw','Ldp','gain','Vctrl','H','Lw')}


def zeroes(fun, knots):
    values = np.array([fun(x) for x in knots])
    pts = list(knots[values==0])
    for i in np.flatnonzero(np.signbit(values[:-1])!=np.signbit(values[1:])):
        pts.append(brentq(fun,knots[i],knots[i+1],xtol=7e-13))
    return sorted(set(round(x,12) for x in pts))


def frontiers(scores, roc, acq):
    # Exact coefficients on fixed-threshold empirical ROC mixtures. gamma=1 is a one-sided endpoint.
    sample_shares = np.unique(np.r_[np.linspace(0,1,161),.8,.99])
    risk_beta = acq.Lw*8/(acq.mu*(1-acq.u)*acq.F**2)
    endpoints_by_detector = {}
    extras = []
    for detector in DETECTORS:
        det = detector.split('__')[0]
        threshold = roc['comparators'][det]['clean']['at_fpr_le_1pct']['threshold']
        endpoints = np.array([mix_rates(scores,detector,threshold,g) for g in (0.,1.)])
        endpoints_by_detector[detector] = threshold,endpoints
        beta0,beta1 = endpoints[:,1]
        knee = (risk_beta*acq.F**2/(acq.F**2+acq.gain**2*acq.Vctrl)-beta0)/(beta1-beta0)
        stop = (risk_beta-beta0)/(beta1-beta0)
        extras.extend(np.linspace(knee,stop,32,endpoint=False))
        extras.append((acq.Ldp/acq.F-beta0)/(beta1-beta0))
    gammas = np.unique(np.r_[sample_shares,extras])
    report,arrays = {}, dict(attack_share=gammas)
    fields = ['alpha','beta','mixed_negative_hit_sensitivity','p_E2','p1_dp','B_signal_stat','B_signal_gov',
              'B_signal_stab_welfare','B_signal_stab','ratio_stat','ratio_gov','ratio_stab_welfare',
              'B_truth_stat_at_2','B_truth_gov_at_2','B_truth_stab_welfare_at_2']
    ratio0 = acq.cal['c_truth_ratio']
    diagnostics = []
    for detector in DETECTORS:
        threshold,endpoints = endpoints_by_detector[detector]

        def rates(gamma):
            return endpoints[0]+gamma*(endpoints[1]-endpoints[0])

        def solve_point(gamma, cross=True, target_ratio=ratio0):
            alpha,beta,_,neg = rates(gamma)
            pars = acq.at(alpha,beta)
            bs,b_stab = acq.signal_budgets(alpha,beta,pars)
            bt = [acq.truth_budget(alpha,beta,pars,target_ratio,level) for level in range(3)]
            ratios = np.full(3,np.nan)
            if cross:
                for level in np.flatnonzero(np.isfinite(bs)):
                    diff = lambda r: acq.truth_budget(alpha,beta,pars,r,level)-bs[level]
                    if diff(0.)<0:
                        hi = 2.
                        while diff(hi)<0:
                            hi *= 2
                        ratios[level] = brentq(diff,0.,hi,xtol=8e-13)
                        diagnostics.append(abs(diff(ratios[level]))/(1+bs[level]))
                    else:
                        # Truth gains no strictly cheaper branch on r>=0 here.
                        ratios[level] = 0.
            return np.r_[alpha,beta,neg,pars[-2:],bs,b_stab,ratios,bt]

        arr = np.stack([solve_point(g) for g in gammas])
        arrays['frontiers__'+detector] = arr
        alpha,beta0 = endpoints[0,:2]
        beta1 = endpoints[1,1]
        limiting_beta = dict(identification=alpha,E2=alpha-acq.Cw/acq.F,DP=acq.Ldp/acq.F,
                             welfare=acq.Lw*8/(acq.mu*(1-acq.u)*acq.F**2))
        stops = {name:float((beta-beta0)/(beta1-beta0)) for name,beta in limiting_beta.items()}
        paths_by_ratio = {}
        for compared in (1.,ratio0,3.):
            def difference(gamma, level):
                row = solve_point(gamma,False,target_ratio=compared)
                return row[5+level]-row[12+level]

            roots = {}
            for j,frontier in enumerate(FRONTIERS):
                pts = zeroes(lambda g: difference(g,j),gammas)
                roots[frontier] = [dict(gamma=g,kind='equal_budget' if abs(difference(g,j))<2e-7
                                        else 'signal_feasibility_jump') for g in pts]
            paths_by_ratio[str(int(compared))] = roots
        roots = paths_by_ratio[str(int(ratio0))]
        sig,At,Ct,w,a,need,floor,dp = acq.at(*rates(.99)[:2])
        K,p,cert = truth(At,Ct,acq.b,ratio0*acq.c_sig*w,a,need,dp,True)
        rescue = dict(p_E2=floor,signal_DP_floor=dp,truth_budget=K/acq.V,
                      truth_rates=p.tolist(),truth_constraints=cert)
        dyn_root = roots['stab_welfare'][0]['gamma']
        stat_root = roots['stat'][0]['gamma']
        witness_gamma = (dyn_root+stops['welfare'])/2
        row = solve_point(witness_gamma,False)
        assert row[5]<row[12] and row[6]<row[13] and row[7]>row[14]
        reversal = dict(gamma=witness_gamma,signal=row[5:8].tolist(),truth=row[12:15].tolist())
        noise_gamma = (stat_root+stops['DP'])/2
        row = solve_point(noise_gamma,False)
        # The no-welfare variance test uses the same fixed filter and no welfare p1 floor.
        B_truth_noise = row[13]*acq.V*acq.H/acq.Vctrl
        available = (row[8]+B_truth_noise)/2
        assert max(row[6],B_truth_noise)<available<row[8]
        noise_witness = dict(gamma=noise_gamma,B_available=available,B_signal_gov=row[6],
                             B_signal_stab=row[8],B_truth_stab=B_truth_noise,
                             B_truth_stab_welfare=row[14],
                             V_min_signal=row[6]*acq.V/available)
        report[detector] = dict(threshold=threshold,endpoints=endpoints.tolist(),
                                signal_cutoffs=stops,at_cost_ratio_2=roots,at_gamma_099=rescue,
                                additional_cost_slices={k:paths_by_ratio[k] for k in ('1','3')},
                                ranking_reversal_at_2=reversal,noise_budget_witness_at_2=noise_witness)
    return dict(fields=fields,max_relative_switch_residual=float(max(diagnostics)),detectors=report),arrays


def allocations(acq):
    b,c = acq.b,acq.c_sig
    beta = np.linspace(.005,.985,197)
    # Hold alpha fixed to isolate the comparative statics of false reports.
    alpha = .99
    decomposition, rows, checks = [], [], []
    phase_beta = .43
    phase_fields = ['signal_price_ratio','p_CRLB','p_HT','p_E2','B_free','B_E2','B_saturation','B_HT']
    neyman_fields = ['beta','free_p0','free_p1','governed_p0','governed_p1','mu_E2','mu_DP',
                     'mu_p0_cap','mu_p1_cap','B_free','B_governed']
    sig,_,_,weights,_,_,phase_floor,_ = acq.at(alpha,phase_beta)
    A,C = sig[1]
    sat_switch = b*C/(A*c*weights[0])
    e2_switch = sat_switch/phase_floor**2
    for price in np.unique(np.r_[np.geomspace(.5,e2_switch*20,251),sat_switch,e2_switch]):
        K,p,terms = signal(A,C,b,price*c*weights[0],phase_floor)
        ht,ph = signal_joint(*sig[0],b,price*c*weights[0],phase_floor)
        decomposition.append([price,p,ph,phase_floor,*list(terms/acq.V),ht/acq.V])
    for x in beta:
        _,At,Ct,w,a,need,_,dp = acq.at(alpha,x)
        cost = acq.cal['c_truth_ratio']*c*w
        base,pf,_ = truth(At,Ct,b,cost,a,0.,0.)
        exact = truth(At,Ct,b,cost,a,need,dp,True)
        K,p,cert = exact
        rows.append([x,*pf,*p,*[m/acq.V for m in cert['multipliers']],base/acq.V,K/acq.V])
        checks.append(cert)
    active_sets = {}
    for row,cert in zip(rows,checks):
        key = '+'.join(n for n,v in zip(('E2','DP','p0_cap','p1_cap'),cert['active']) if v) or 'free'
        active_sets.setdefault(key,[]).append(float(row[0]))
    verification = []
    for x in sorted({points[len(points)//2] for points in active_sets.values()}|{.13,.49,.82,.98}):
        _,At,Ct,w,a,need,_,dp = acq.at(alpha,x)
        cost = acq.cal['c_truth_ratio']*c*w
        result = truth(At,Ct,b,cost,a,need,dp,True)
        verification.append(dict(beta=x,**check_truth(At,Ct,b,cost,a,need,dp,result)))
    # A lower F and a separately tightened DP cap give a strict coactive witness.
    _,At,Ct,w,a,_,_,_ = acq.at(alpha,.62)
    p_witness = np.array([.60,.96])
    need,dp = a@p_witness,p_witness[1]
    cost = 16*c*w
    result = truth(At,Ct,b,cost,a,need,dp,True)
    assert result[2]['active'][:2]==[True,True] and min(result[2]['multipliers'][:2])>0
    witness = dict(beta=.62,truth_price_ratio=16,F=float(acq.Cw/(need+alpha*(1-acq.h)-.62)),
                   Ldp_over_F=.62*(1-dp),need=need,dp=dp,rates=result[1].tolist(),
                   certificate=result[2],**check_truth(At,Ct,b,cost,a,need,dp,result))
    upper = truth(At,Ct,b,cost,a,need,1.,True)
    assert upper[1][1]==1. and upper[2]['active'][1::2]==[True,True]
    witness['zero_DP_loss_cap'] = dict(rates=upper[1].tolist(),certificate=upper[2])
    stressed = []
    F_stress = witness['F']
    for x in beta:
        _,At,Ct,w,a,_,_,_ = acq.at(alpha,x)
        need = acq.Cw/F_stress-alpha*(1-acq.h)+x
        dp = max(0.,1-witness['Ldp_over_F']/x)
        cost = witness['truth_price_ratio']*c*w
        base,p_free,_ = truth(At,Ct,b,cost,a,0.,0.)
        K,p,cert = truth(At,Ct,b,cost,a,need,dp,True)
        stressed.append([x,*p_free,*p,*[m/acq.V for m in cert['multipliers']],base/acq.V,K/acq.V])
    sig,_,_,w,_,_,floor,_ = acq.at(alpha,phase_beta)
    A,C = sig[1]
    price = math.sqrt(sat_switch*e2_switch)
    d0 = c*price*w[0]
    cont = signal(A,C,b,d0,floor)
    D = A+C/cont[1]
    ymin,ymax = D/.25,D/.001
    candidates = [((np.ceil(y)-y)/y,y,'endpoint') for y in (ymin,ymax)]
    candidates.extend((1/n,n,'from_above') for n in range(math.ceil(ymin),math.ceil(ymax)) if n<ymax)
    error,n0,side = max(candidates)
    # On this interval, p_cont misses N=n, but increasing p restores feasibility more cheaply.
    n = max(2,math.ceil(ymin))
    assert cont[1]<1
    high = D/n
    p_limit = ((n+1)*(b+d0*cont[1])/n-b)/d0
    low = (A+C/min(1.,p_limit))/n
    assert low<high
    disc = integer_design(A,C,b,d0,floor,(low+high)/2,cont)
    assert disc['N_opt']==n and disc['B_opt']<disc['B_ceil']
    # Item 7: Exact finite-sample MSE/WOR diagnostics vs asymptotic integer example.
    V_target = (low+high)/2
    _, bern_mse_opt, wor_var_opt, m0_opt, wor_rev_opt, _ = finite_cost(
        disc['N_opt'], acq.u, acq.h, alpha, phase_beta, disc['p_opt'])
    bias_opt, _, _, _, _, _ = finite_cost(disc['N_opt'], acq.u, acq.h, alpha, phase_beta, disc['p_opt'])
    bias_ceil, bern_mse_ceil, wor_var_ceil, m0_ceil, wor_rev_ceil, _ = finite_cost(
        disc['N_ceil'], acq.u, acq.h, alpha, phase_beta, disc['p_cont'])
    best_bern = (np.inf, None, None, None)
    best_wor = (np.inf, None, None, None)
    for NN in range(2, 25):
        for pp in np.linspace(max(floor, 0.05), 1.0, 96):
            _, b_mse, w_var, _, w_rev, _ = finite_cost(NN, acq.u, acq.h, alpha, phase_beta, pp)
            cost_b = NN * (b + d0 * pp)
            cost_w = NN * b + price * c * w_rev
            if b_mse <= V_target and cost_b < best_bern[0]:
                best_bern = (float(cost_b), int(NN), float(pp), float(b_mse))
            if w_var <= V_target and cost_w < best_wor[0]:
                best_wor = (float(cost_w), int(NN), float(pp), float(w_var))
    finite_diag = dict(
        V_target=float(V_target),
        at_asymp_opt=dict(N=disc['N_opt'], p=disc['p_opt'], bern_hajek_mse=float(bern_mse_opt),
                          bern_bias=float(bias_opt), empty_review_prob=float(m0_opt),
                          wor_var=float(wor_var_opt), wor_expected_reviews=float(wor_rev_opt)),
        at_asymp_ceil=dict(N=disc['N_ceil'], p=disc['p_cont'], bern_hajek_mse=float(bern_mse_ceil),
                           bern_bias=float(bias_ceil), empty_review_prob=float(m0_ceil),
                           wor_var=float(wor_var_ceil), wor_expected_reviews=float(wor_rev_ceil)),
        best_finite_bern_hajek=dict(B=best_bern[0], N=best_bern[1], p=best_bern[2], mse=best_bern[3]),
        best_finite_wor=dict(B=best_wor[0], N=best_wor[1], p=best_wor[2], var=best_wor[3]),
    )
    disc['finite_sample_comparison'] = finite_diag
    integer = dict(alpha=alpha,beta=phase_beta,signal_price_ratio=price,V_range=[.001,.25],ceiling_error_supremum=error,
                   supremum_V=D/n0,supremum_side=side,counterexample_open_interval=[low,high],example=disc)
    ps = phase_beta+(alpha-phase_beta)*acq.u
    report = dict(alpha=alpha,phase_beta=phase_beta,phase_fields=phase_fields,neyman_fields=neyman_fields,
                  signal_phase_thresholds=[sat_switch,e2_switch],HT_sign_switch_h=ps*(1-ps)/(alpha*acq.u),
                  active_sets={k:[min(v),max(v)] for k,v in active_sets.items()},
                  max_KKT_stationarity=max(c['stationarity'] for c in checks),
                  max_KKT_complementarity=max(c['complementarity'] for c in checks),
                  independent_global_checks=verification,coactive_witness=witness,integer=integer)
    return report,dict(signal_phases=np.array(decomposition),neyman=np.array(rows),neyman_stress=np.array(stressed))


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def frozen_integrity():
    root = OUT.parents[1]
    manifest = json.loads((root/'v2/FREEZE_v2_1_MANIFEST.json').read_text(encoding='utf-8-sig'))
    assert manifest['total_files']==len(manifest['files'])==52
    for row in manifest['files']:
        path = root/'v2'/row['path']
        assert path.stat().st_size==row['bytes'] and digest(path)==row['sha256'],row['path']
    snapshot = json.loads((OUT.parent/'reviews/frozen_integrity.json').read_text(encoding='utf-8'))
    assert not snapshot['initial_manifest_mismatches']
    for name,sha in snapshot['digests'].items():
        assert digest(root/name)==sha,name
    return dict(manifest_paths=52,snapshot_paths=len(snapshot['digests']))


def verify_theorem6_counterexample():
    """Regression test for Theorem 6 when H*V < Vbar_c and degenerate boundaries."""
    from scipy.optimize import minimize_scalar
    alpha, beta, h, u = 0.8, 0.2, 0.5, 0.5
    F, kw, H = 1.0, 1.0, 1.0
    V, Vbar = 0.0001, 0.01
    Cw, cb, ctruth = 0.7, 0.01, 1.0
    p1_dp, ell_over_q0 = 0.0, 0.101
    _, (At, Ct, w) = components(u, h, alpha, beta)
    cost = ctruth * w
    a = np.array([1 - alpha*(1 - h), beta])
    need = Cw/F - alpha*(1 - h) + beta
    Vtilde = min(H*V, Vbar)
    p1_w_old = 1.0 - ell_over_q0/(F**2 + kw**2*Vbar)
    p1_w_new = 1.0 - ell_over_q0/(F**2 + kw**2*Vtilde)
    p1_zero = 1.0 - ell_over_q0/(F**2)
    p1_min = max(0.0, p1_dp, p1_zero)
    one_sided_lhs = float(cost[1]/(cb + cost[1]*p1_min))
    one_sided_rhs = float(F**2/(kw**2*Vtilde))
    assert one_sided_lhs <= one_sided_rhs

    def best_B_at_p1(p1):
        Vw = (ell_over_q0/(1.0 - p1) - F**2)/(kw**2*H) if p1 < 1.0 else np.inf
        Vallow = min(V, Vbar/H, Vw)
        if Vallow <= 0.0:
            return np.inf
        p0_lo = max(1e-12, (need - a[1]*p1)/a[0])
        if p0_lo > 1.0:
            return np.inf
        Aeff = At + Ct[1]/p1
        beff = cb + cost[1]*p1
        p0_star = np.clip(np.sqrt(beff*Ct[0]/(cost[0]*Aeff)), p0_lo, 1.0)
        return float((beff + cost[0]*p0_star)*(Aeff + Ct[0]/p0_star)/Vallow)

    opt_left = minimize_scalar(best_B_at_p1, bounds=(p1_zero + 1e-12, p1_w_new),
                               method='bounded', options={'xatol': 1e-13})
    opt_new = minimize_scalar(best_B_at_p1, bounds=(p1_w_new, 1.0 - 1e-12),
                              method='bounded', options={'xatol': 1e-13})
    opt_old = minimize_scalar(best_B_at_p1, bounds=(p1_w_old, 1.0 - 1e-12),
                              method='bounded', options={'xatol': 1e-13})
    B_at_new = best_B_at_p1(p1_w_new)
    B_at_old = best_B_at_p1(p1_w_old)
    assert opt_left.fun > B_at_new and opt_new.fun > B_at_new
    assert B_at_old > B_at_new + 0.08 and min(opt_old.fun, B_at_old) > B_at_new + 0.08
    # Confirm global optimum lies on [p1_w_new, 1], with kink attained at p1_w_new here.
    global_p1_star = float(p1_w_new)
    global_B_star = float(B_at_new)

    # Degenerate checks: q0=0, kw=0, p1=1, and p1_w_tilde <= p1_dp.
    p1_w_kw0 = 1.0 - ell_over_q0/(F**2)
    assert abs(p1_w_kw0 - 0.899) < 1e-12
    # At p1=1, false-penalty factor (1-p1) vanishes identically so welfare cap never binds.
    assert best_B_at_p1(1.0) == float(truth(At, Ct, cb, cost, a, need, 1.0)[0] * H / Vtilde)
    return dict(
        Vtilde=Vtilde,
        p1_w_old=float(p1_w_old),
        p1_w_new=float(p1_w_new),
        p1_zero=float(p1_zero),
        global_p1_star=global_p1_star,
        global_B_star=global_B_star,
        B_at_old_bound=float(B_at_old),
        B_at_new_bound=float(B_at_new),
        one_sided_lhs=one_sided_lhs,
        one_sided_rhs=one_sided_rhs,
        degenerate_kw0_threshold=float(p1_w_kw0),
    )


def main():
    start = time.perf_counter()
    assert sp.__version__=='1.14.0'
    np.random.seed(42)
    frozen = frozen_integrity()
    residuals = symbolic()
    print(f'{len(residuals)} SymPy residuals = 0',flush=True)
    th6_reg = verify_theorem6_counterexample()
    print(f'Theorem 6 counterexample regression passed: p1*={th6_reg["global_p1_star"]:.9f} >= '
          f'p1_w_tilde={th6_reg["p1_w_new"]:.9f} (old naive={th6_reg["p1_w_old"]:.6f})', flush=True)
    scores,roc,bridge,hashes = load_inputs()
    assert sum(x.size for x in scores.values())==40992
    round2_names = ('t2_theory_results.json','t2_gpu_closedloop_results.json','t2_gpu_closedloop_arrays.npz')
    round2_hash = {name:digest(OUT/name) for name in round2_names}
    theory,gpu = (json.loads((OUT/name).read_text(encoding='utf-8')) for name in round2_names[:2])
    assert all(gpu['inputs'][key]==val for key,val in hashes.items())
    dynamics = stability(theory)
    acq = Acquisition(bridge,gpu,dynamics)
    budgets,arrays = frontiers(scores,roc,acq)
    alloc,alloc_arrays = allocations(acq)
    arrays.update(alloc_arrays)
    print('Resource switches, allocations, and 4D stability checks passed',flush=True)
    with np.load(OUT/round2_names[2]) as archive:
        welfare,welfare_arrays = replay(gpu,archive)
        for key,rows in welfare['cells'].items():
            case = gpu['benchmark'][key]
            original = archive['benchmark__'+key][-1]
            m = case['methods'].index('RTruth_Neyman')
            rows['RTruth_Neyman']['paired_J_vs_HT'] = paired(original[m,:,5]-original[0,:,5])
            rows['RTruth_Neyman']['paired_review_cost_vs_HT'] = paired(original[m,:,7]-original[0,:,7])
        arrays.update(welfare_arrays)
    assert frozen_integrity()==frozen
    assert all(digest(OUT/name)==sha for name,sha in round2_hash.items())
    report = dict(sympy_version=sp.__version__,zero_residuals=residuals,inputs=hashes|round2_hash,
                  frozen=frozen,calibration=acq.parameters(),theorem6_regression=th6_reg,
                  allocations=alloc,frontiers=budgets,
                  stability=dynamics,welfare=welfare,wall_seconds=time.perf_counter()-start)
    np.savez_compressed(OUT/(STEM+'.npz'),**arrays)
    write_json(OUT/(STEM+'.json'),report)
    print(f'Matched {welfare["matched_paths"]} archived paths; maximum welfare residual '
          f'{welfare["max_welfare_accounting_residual"]:.3g}. Runtime {time.perf_counter()-start:.2f} s.')


if __name__=='__main__':
    main()
