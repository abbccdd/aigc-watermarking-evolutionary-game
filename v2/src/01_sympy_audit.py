"""Independent Round 1 audit. Run with mathmodel/python.exe -B."""

import hashlib
import itertools
import json
import platform
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import scipy
import sympy as sp
from scipy.linalg import solve_continuous_lyapunov
from scipy.optimize import brentq, minimize_scalar
from scipy.special import ndtr, ndtri


V2 = Path(__file__).resolve().parents[1]
R = sp.Rational
W, X, C, Y, Z = sp.symbols("w x_w x_c y z", real=True)
STATE = (W, X, C, Y, Z)
F0, ALPHA = sp.symbols("F_w0 alpha_w", positive=True)
RHO = R(1, 4)
FINE = 4


def binary(s):
    return s * (1 - s)


def plain(value):
    if isinstance(value, sp.Basic):
        return str(value)
    if isinstance(value, complex):
        return [value.real, value.imag]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(type(value))


def exact_equal(first, second=0):
    assert sp.factor(first - second) == 0, (first, second)


def protocol_and_closure():
    w, z, rho, xi, eta, a, b = sp.symbols("w z rho xi eta alpha beta", real=True)
    e = rho + (1-rho)*w
    h = eta*(1-z)
    q = e*(1-h) + w*xi*h
    exact_equal(e-q, h*((1-xi)*w + rho*(1-w)))
    exact_equal(1-q, (1-e)*(1-h)+(1-w*xi)*h)
    beta_boundary = a*q/e
    exact_equal((a*q-b*e)/e, beta_boundary-b)
    exact_equal(q.subs({w: 0, z: 0, eta: 1}), 0)
    reversal = {w: 1, z: 0, eta: R(3, 4), xi: 1, a: R(4, 5), b: R(2, 5)}

    gap_w, gap_c, k, phi, d = sp.symbols("A_w A_c kappa Phi D", real=True)
    p = sp.Matrix([(1-X)*(1-C)+d, X*(1-C)-d, (1-X)*C-d, X*C+d])
    u = sp.Matrix([0, gap_w, gap_c, gap_w+gap_c-k])
    dp = sp.matrix_multiply_elementwise(p, u-sp.ones(4, 1)*p.dot(u))
    dx, dc = dp[1]+dp[3], dp[2]+dp[3]
    dd = sp.Poly(sp.expand(dp[3]-C*dx-X*dc), d)
    expected = (k*d**2 + d*((1-2*X)*gap_w+(1-2*C)*gap_c-k*(1-X-C))
                -k*binary(X)*binary(C))
    exact_equal(dd.as_expr(), expected)
    exact_equal(dx, binary(X)*gap_w + d*gap_c - k*p[3]*(1-X))
    exact_equal(dc, binary(C)*gap_c + d*gap_w - k*p[3]*(1-C))
    exact_equal(p[0]*p[3]-p[1]*p[2], d)
    log_q = sp.factor(dp[0]/p[0]-dp[1]/p[1]-dp[2]/p[2]+dp[3]/p[3])
    bins = [sp.symbols(f"g{i}", real=True) for i in range(5)]
    faces = 0
    for face in itertools.product((None, 0, 1), repeat=5):
        pinned = {s: v for s, v in zip(STATE, face) if v is not None}
        if pinned:
            faces += 1
            for s, gap in zip(STATE, bins):
                if s in pinned:
                    exact_equal((binary(s)*gap).subs(pinned))
    return {
        "specification": {
            "q": q, "effective_weight_minus_q": sp.factor(e-q),
            "one_minus_q": (1-e)*(1-h)+(1-w*xi)*h,
            "coordinate_faces_verified": faces,
            "dimension": "Every payoff gap is utility per common model period; probability cannot absorb theta_p*y*R_c unless it is explicitly normalized.",
            "missing_accounting": [
                "Differentiate signal, reported, reviewed and sanctioned events.",
                "Structure I reviews suppressed compliant alarms as well as violations under the §4.1 formula; audit sanction incidence must follow the review rule.",
                "§4.3 placeholder and appendix disagree over subsidy/neglect terms; false-alarm review and appeal costs are absent from the replicator payoffs.",
            ],
        },
        "C0": {"verdict": "VERIFIED", "Ddot": dd.as_expr(), "Ddot_at_zero": sp.factor(dd.eval(0)),
               "water_marginal": sp.factor(dx), "copyright_marginal": sp.factor(dc),
               "cross_product_identity": d},
        "H1": {"verdict": "NEEDS REVISION", "report_I": (a-b)*(1-h), "report_II": a*(1-h)-b,
               "effective_I": (a-b)*q, "effective_II": a*q-b*e,
               "inverse_condition": "beta > alpha*[1-h*(1-w*xi/e)]",
               "threshold": beta_boundary,
               "report_inverse_but_effective_positive": {
                   "inputs": {str(s): v for s, v in reversal.items()},
                   "report_gap": (a*(1-h)-b).subs(reversal),
                   "sanction_gap": sp.simplify((a*q-b*e).subs(reversal)),
               }},
        "log_Q": {"independent": log_q, "joint": log_q.subs(k, k-phi)},
    }


def prototype(delta=0, x_ref=R(3, 4), beta=R(1, 5), copyright_cost=1,
              c_ref=R(1, 3), cost_w=None, audit_gap=R(3, 5), fine_weight=True):
    """Exact appendix specialization. R_g,w=F_w0 or fixed at 4."""
    alpha0 = R(4, 5)
    credit = R(3, 8)-R(1, 20)
    gov_cost = 3*alpha0*(1-x_ref)+credit*(1-c_ref)
    return dict(delta=delta, x_ref=x_ref, c_ref=c_ref, beta=beta,
                cw=4*(alpha0-beta)*R(5, 8) if cost_w is None else cost_w,
                cc=copyright_cost, cg=gov_cost, audit_gap=audit_gap,
                fine_weight=fine_weight)


def exact_model(p, kw=0, kc=2, delay=None, surcharge=0, audit_deficit=None):
    delayed = X if delay is None else delay
    q = RHO+R(3, 4)*W-R(1, 8)*(1-Z)
    a_c = R(1, 2)+p["delta"]*(X-p["x_ref"])
    f_w = F0+kw*(p["x_ref"]-delayed)
    f_c = 4+kc*(p["c_ref"]-C)
    r_w = F0 if p["fine_weight"] else 4
    exposure = ((1-X)*ALPHA+(1-C)*a_c)/2
    audit = p["audit_gap"] if audit_deficit is None else -audit_deficit
    return sp.Matrix([
        (1-X)*R(3, 4)*ALPHA*r_w+(1-C)*(R(3, 4)*a_c-R(1, 20))-p["cg"],
        q*(ALPHA-p["beta"])*f_w-p["cw"],
        q*(a_c-R(1, 10))*f_c-p["cc"],
        (1-C)*a_c*(1+W)/4-1,
        audit+W*R(3, 4)*(1+surcharge*(1-W)**2)*exposure,
    ])


def equilibrium_derivatives(gaps, free, point):
    if not free:
        return [sp.S.Zero, sp.S.Zero]
    rows = sp.Matrix([gaps[STATE.index(s)] for s in free])
    linear = rows.jacobian(free).subs(point)
    assert linear.det() != 0
    deriv = -linear.inv()*rows.jacobian((F0, ALPHA)).subs(point)
    return list(deriv[free.index(C), :]) if C in free else [sp.S.Zero, sp.S.Zero]


def h2_equilibria(p):
    gaps = exact_model(p)
    fixed = {F0: 4, ALPHA: R(4, 5)}
    f = sp.matrix_multiply_elementwise(sp.Matrix([binary(s) for s in STATE]), gaps)
    jac = f.jacobian(STATE)
    equilibria = []
    for y, z in itertools.product((0, 1), repeat=2):
        for mode in itertools.product((0, None, 1), repeat=3):
            pinned = {s: v for s, v in zip(STATE[:3], mode) if v is not None} | {Y: y, Z: z}
            free = [s for s in STATE if s not in pinned]
            g = gaps.subs(fixed | pinned)
            replacements = {}
            if X in free and W in free:
                replacements[W], = sp.solve(g[1], W)
            elif X in free and g[1] != 0:
                continue
            if C in free:
                replacements[C], = sp.solve(g[2].subs(replacements), C)
            remaining = [s for s in free if s not in replacements]
            if remaining:
                assert len(remaining) == 1
                target = remaining[0]
                eq = sp.factor(sp.together(g[0].subs(replacements)))
                if W not in free:
                    raise AssertionError("Unexpected indifferent watermark boundary")
                roots = sp.solve(eq, target)
                candidates = [replacements | {target: root} for root in roots]
            else:
                candidates = [replacements]
            for candidate in candidates:
                if any(val.is_real is False for val in candidate.values()):
                    continue
                solution = {s: sp.simplify(candidate[s].subs(candidate)) for s in free}
                if any(not (0 < float(v) < 1) for v in solution.values()):
                    continue
                point = pinned | solution | fixed
                for s in free:
                    exact_equal(gaps[STATE.index(s)].subs(point))
                derivatives = equilibrium_derivatives(gaps, free, point)
                spectrum = np.linalg.eigvals(np.array(jac.subs(point), dtype=float))
                # Also retain the full 5D ODE classification at boundary equilibria.
                equilibria.append({
                    "active_slices": [*mode, y, z], "state_exact": [point[s] for s in STATE],
                    "state": [float(point[s]) for s in STATE], "dx_c_dF_w0": derivatives[0],
                    "dx_c_dalpha_w": derivatives[1],
                    "derivatives": [float(v) for v in derivatives],
                    "spectral_abscissa": max(spectrum.real),
                })
    return equilibria


def h2():
    cases = {}
    for name, delta, x_ref, fine_weight in [
        ("S0_fixed_performance", 0, R(1, 4), False),
        ("S0_fine_linked", 0, R(1, 4), True),
        ("S1_fine_linked_reversal", R(3, 5), R(1, 4), True),
        ("S1_weak_fine_linked", R(1, 5), R(1, 4), True),
    ]:
        p = prototype(delta, x_ref, fine_weight=fine_weight)
        equilibria = h2_equilibria(p)
        target = next(e for e in equilibria if e["active_slices"] == [None, None, None, 0, 1])
        nominal = dict(zip(STATE, [R(1, 2), R(1, 4), R(1, 3), 0, 1])) | {F0: 4, ALPHA: R(4, 5)}
        anchored = sp.matrix_multiply_elementwise(
            sp.Matrix([binary(s) for s in STATE]), exact_model(p, kw=8))
        anchored_spectrum = np.linalg.eigvals(np.array(anchored.jacobian(STATE).subs(nominal), dtype=float))
        cases[name] = {"parameters": p, "target": target, "equilibria": equilibria,
                       "target_spectrum_with_gain_8_reanchored_at_each_equilibrium": anchored_spectrum}
    s0 = cases["S0_fine_linked"]["target"]
    s1 = cases["S1_fine_linked_reversal"]["target"]
    assert s0["derivatives"][0] < 0 < s1["derivatives"][0]
    ax, bc, kc, m, n, policy, dw = sp.symbols("A B K M N G_policy w_policy", real=True)
    dx, dc = sp.symbols("dx dc", real=True)
    i = sp.solve([ax*dx+bc*dc-policy, kc*dc-m*dx-n*dw], [dx, dc])
    exact_equal(i[dc], (ax*n*dw+m*policy)/(ax*kc+bc*m))
    # S0 with w fixed and a strict pure water/copyright branch: decoupling but no substitution.
    p = prototype(cost_w=R(1, 4), copyright_cost=2)
    g = exact_model(p)
    point = dict(zip(STATE, [0, 1, 0, 0, 1])) | {F0: 4, ALPHA: R(4, 5)}
    branches = [float(v) for v in g.subs(point)]
    assert branches[0] < 0 < branches[1] and branches[2] < 0
    # On the p01=0 face, coexistence of 00, 10, 11 requires A_w=0 and A_c=kappa.
    kappa = sp.symbols("kappa", real=True)
    x, c = sp.symbols("x c", real=True)
    p = prototype()
    g = exact_model(p).subs({Y: 0, Z: 1, W: R(1, 2), F0: 4, ALPHA: R(4, 5), X: x, C: c})
    c_k, = sp.solve(g[2]-kappa, c)
    x_k, = sp.solve(g[0].subs(c, c_k), x)
    assert 0 < c_k.subs(kappa, R(1, 10)) < x_k.subs(kappa, R(1, 10)) < 1
    return {"verdict": "NEEDS REVISION", "equilibrium_cases": cases, "mixed_branch_derivative": i[dc],
            "decoupling_example": {"point": [0, 1, 0, 0, 1], "gaps": branches, "derivatives": [0, 0]},
            "six_dimensional_face": {"support": ["00", "10", "11"], "x_c": c_k,
                                     "x_w": x_k, "dxc_dkappa": sp.diff(c_k, kappa)}}


def integrate(rhs, start, times, step=0.005):
    """Classical fixed-step RK4, returning samples on a uniform output grid."""
    trajectory = [np.asarray(start, dtype=float)]
    for left, right in zip(times[:-1], times[1:]):
        count = int(np.ceil((right-left)/step-1e-12))
        dt = (right-left)/count
        u = trajectory[-1].copy()
        for _ in range(count):
            k1 = rhs(u)
            k2 = rhs(u+dt*k1/2)
            k3 = rhs(u+dt*k2/2)
            k4 = rhs(u+dt*k3)
            u += dt*(k1+2*k2+2*k3+k4)/6
        trajectory.append(u)
    return np.array(trajectory)


def h3_and_e1(log_q):
    p = prototype()
    gaps = exact_model(p, kw=4)
    f = sp.matrix_multiply_elementwise(sp.Matrix([binary(s) for s in STATE]), gaps)
    point = dict(zip(STATE, [R(1, 2), R(3, 4), R(1, 3), 0, 1])) | {F0: 4, ALPHA: R(4, 5)}
    assert f.subs(point) == sp.zeros(5, 1)
    j_symbolic = f.jacobian(STATE).subs(point)
    j = np.array(j_symbolic, dtype=float)
    spectrum = np.linalg.eigvals(j)
    assert max(spectrum.real) < 0
    p_lyap = solve_continuous_lyapunov(j.T, -np.eye(5))
    residual = np.linalg.norm(j.T@p_lyap+p_lyap@j+np.eye(5), ord=np.inf)
    min_eig = np.linalg.eigvalsh(p_lyap)[0]
    assert min_eig > 0 and residual < 1e-12

    a, b, m, n, damping = sp.symbols("a b w_star x_star damping", positive=True)
    static = sp.Matrix([-a*binary(W)*(X-n), b*binary(X)*(W-m)])
    energy_gradient = sp.Matrix([b*(W-m)/binary(W), a*(X-n)/binary(X)])
    exact_equal(static.dot(energy_gradient))
    exact_equal((static-sp.Matrix([0, damping*binary(X)*(X-n)])).dot(energy_gradient),
                -a*damping*(X-n)**2)

    g = sp.lambdify([STATE], gaps.subs({F0: 4, ALPHA: R(4, 5)}), "numpy", cse=True)
    start = np.array([0.60, 0.63, 0.40, 0.22, 0.70])
    w, x, c, y, z = start
    platform = [(1-x)*(1-c), x*(1-c), (1-x)*c, x*c]
    start6 = [w, *platform, y, z]
    times = np.linspace(0, 25, 251)

    def rhs5(u):
        return binary(u)*g(u).ravel()

    def rhs6(u, interaction):
        w, p00, p10, p01, p11, y, z = u
        pop = u[1:5]
        gw, aw, ac, gy, gz = g([w, p10+p11, p01+p11, y, z]).ravel()
        payoffs = np.array([0, aw, ac, aw+ac-interaction])
        return np.r_[binary(w)*gw, pop*(payoffs-pop@payoffs), binary(y)*gy, binary(z)*gz]

    baseline = integrate(rhs5, start, times)
    trajectories = []
    for kappa in (-2, 0, 2):
        coarse = integrate(lambda u: rhs6(u, kappa), start6, times)
        tr = integrate(lambda u: rhs6(u, kappa), start6, times, 0.0025)
        marg = tr[:, [0, 2, 3, 5, 6]].copy()
        marg[:, 1:3] += tr[:, 4, None]
        d = tr[:, 4]-marg[:, 1]*marg[:, 2]
        assert np.max(np.abs(tr[:, 1:5].sum(axis=1)-1)) < 1e-11 and tr.min() >= 0
        trajectories.append({
            "kappa": kappa, "end_marginals": marg[-1], "end_joint": tr[-1, 4],
            "max_abs_D": max(abs(d)), "max_pointwise_marginal_gap_vs_5D": np.max(abs(marg-baseline)),
            "halved_dt_error_inf": np.max(abs(tr-coarse)),
            "sampled_trajectory_t_xw_xc_p11_D": np.column_stack((times, marg[:, 1:3], tr[:, 4], d)),
        })
    assert trajectories[1]["max_abs_D"] < 1e-9
    assert trajectories[1]["max_pointwise_marginal_gap_vs_5D"] < 1e-8

    # Marginals held fixed by a constructed phase portrait. d ln(Q)/dD=sum(1/p).
    phase = []
    for x, c in [(.85, .8), (.7, .7), (.95, .95)]:
        lower, upper = max(0, x+c-1), min(x, c)
        grid = np.linspace(0, 8, 81)

        def log_odds(joint):
            return np.log(joint)+np.log(1-x-c+joint)-np.log(x-joint)-np.log(c-joint)

        paths = []
        for reward in (0, 2, 4):
            joints = [brentq(lambda j: log_odds(j)-(reward-2)*t,
                             lower+1e-12, upper-1e-12, xtol=1e-14) for t in grid]
            paths.append({"Phi": reward, "sampled_t_p11": np.column_stack((grid, joints)),
                          "asymptotic_gap_from_product": (lower if reward < 2 else upper if reward > 2 else x*c)-x*c})
        phase.append({"marginals": [x, c], "lower": lower, "upper": upper, "phase_paths": paths})
    frozen_examples = []
    for label, advantages, interaction in [
        ("Phi_gt_kappa_but_00_dominates", [-2, -2], -1),
        ("Phi_lt_kappa_but_11_dominates", [3, 3], 2),
    ]:
        u = np.array([0, *advantages, sum(advantages)-interaction])
        weights = np.exp(20*(u-u.max()))
        frozen_examples.append({"case": label, "payoffs": u, "p_at_t20": weights/weights.sum()})
    return (
        {"verdict": "QUALIFIED", "prototype": p, "equilibrium": [point[s] for s in STATE],
         "static_first_integral_gradient": list(energy_gradient), "dynamic_energy_derivative": -a*damping*(X-n)**2,
         "jacobian_exact": j_symbolic.tolist(), "eigenvalues": spectrum,
         "P": p_lyap, "P_min_eigenvalue": min_eig, "lyapunov_residual_inf": residual,
         "start": start, "end_5D": baseline[-1], "full_vs_base": trajectories},
        {"verdict": "QUALIFIED", "log_Q_derivative": log_q, "fixed_marginal_phase_portrait": phase,
         "payoff_counterexamples": frozen_examples},
    )


def h4_cost():
    # Copyright fixed at c=0; fine-independent institutional R_g,w=4.
    p = prototype(copyright_cost=2, c_ref=0, fine_weight=False)
    w, x, q, mu = sp.symbols("w x q C_w", real=True)
    a, b, a_c, eta, eta_c, xi, rho, f, fa, shortage, gamma = sp.symbols(
        "alpha beta alpha_c eta eta_c xi rho F Fa H gamma_a", positive=True)
    exposure = (1-x)*a*eta+a_c*eta_c
    tpr = sp.symbols("r_att r_clean gamma_rem", real=True)
    beta = (1-tpr[2])*(1-tpr[1])+tpr[2]*(1-tpr[0])
    wcrit = shortage/(xi*fa*exposure)
    ccrit = f*(a-b)*(rho+(1-rho)*wcrit)
    dcdb = sp.factor(sp.diff(ccrit, b))
    exact_equal(sp.diff(ccrit.subs(b, beta), tpr[2]), dcdb*(tpr[1]-tpr[0]))
    required = (shortage/(w*xi*exposure)-fa)/(1-w)**2
    candidate_polynomial = -shortage+3*shortage*w-2*fa*xi*exposure*w*w
    exact_equal(sp.diff(required, w), candidate_polynomial/(xi*exposure*w*w*(1-w)**3))
    # H/(xi*exposure)=3/5, Fa=1; a fixed cost interval maps to w in [1/4, 3/4].
    audit_exposure = (R(1, 4)*R(4, 5)+R(1, 2))/2
    h = R(3, 5)*R(3, 4)*audit_exposure
    wm = [R(1, 4), R(3, 4)]
    number_required = sp.factor(required.subs({shortage: R(3, 5), xi: 1, exposure: 1, fa: 1}))
    exact_candidates = [*wm, *(r for r in sp.solve(sp.diff(number_required, w), w)
                               if r.is_real and wm[0] < r < wm[1])]
    gamma_inf = max(sp.S.Zero, *(number_required.subs(w, point) for point in exact_candidates))
    wc = R(3, 5)
    cost = 4*R(3, 5)*(RHO+R(3, 4)*wc)
    p["cw"] = mu
    g = exact_model(p, kw=4, audit_deficit=h).subs({F0: 4, ALPHA: R(4, 5), C: 0, Y: 0, Z: 1-q})
    point = {W: wc, X: R(3, 4), q: 0, mu: cost}
    assert g[0].subs(point) == g[1].subs(point) == g[4].subs(point) == 0
    nullclines = g[:2, :]
    tangent = -nullclines.jacobian((W, X)).subs(point).inv()*nullclines.diff(q).subs(point)
    quadratic = -((sp.Matrix([[g[4]]]).jacobian((W, X)).subs(point)*tangent)[0]+g[4].diff(q).subs(point))
    transversality = -R(3, 4)*audit_exposure/(4*R(3, 5)*R(3, 4))
    assert quadratic != 0 and transversality != 0
    multi = sorted(float(sp.re(root)) for root in sp.nroots(w*(1+8*(1-w)**2)-R(49, 50))
                   if abs(float(sp.im(root))) < 1e-10 and 0 < float(sp.re(root)) < 1)
    assert len(multi) == 3
    return {"Ccrit": ccrit, "wcrit": wcrit, "beta_from_ROC": beta, "dCcrit_dbeta": dcdb,
            "surcharge_required_at_w": required, "surcharge_stationary_numerator": candidate_polynomial,
            "example": {"wcrit": wc, "Ccrit": cost, "gamma_inf": gamma_inf,
                        "surcharge_w_interval": wm, "deficit_H": h,
                        "center_quadratic_in_one_minus_z": quadratic,
                        "d_transverse_eigenvalue_dCw": transversality},
            "multiple_surcharge_crossings": {"gamma_a": 8, "H_over_xi_K": .98, "w_roots": multi}}


def hopf_2d(w, x, alpha, beta, gain, *, fixed_cost=False):
    """Positive-frequency first Hopf of lambda^2+b*lambda*exp(-lambda*tau)+c."""
    enforce = .25+.75*w
    d = alpha-beta
    a = 3*alpha*binary(x)
    m = 3*d*binary(w)
    b = gain*d*enforce*binary(x)
    c = a*m
    omega = (b+np.sqrt(b*b+4*c))/2
    tau = np.pi/(2*omega)
    lam = 1j*omega
    delay = np.exp(-lam*tau)
    denominator = 2*lam+b*delay*(1-lam*tau)
    crossing = (b*lam**2*delay/denominator).real
    gain_derivative = -tau*(b/gain)/(2*omega-b)
    db_dbeta, dc_dbeta = -b/d, -c/d
    if fixed_cost:
        dw_dbeta = enforce/(.75*d)
        db_dbeta = 0.
        dc_dbeta += c*(1-2*w)*dw_dbeta/binary(w)
    beta_derivative = -tau*(omega*db_dbeta+dc_dbeta)/(omega*(2*omega-b))
    assert abs(lam**2+b*lam*delay+c) < 1e-12 and crossing > 0
    return omega, tau, crossing, gain_derivative, beta_derivative


def normal_form_2d(w, x, alpha, beta, gain, omega, tau):
    # Taylor in logit coordinates: s'=s(1-s), s''=s'(1-2s), s'''=s'(1-6s').
    # The multilinear forms act on [current w, current x, delayed x].
    sx, sw = binary(x), binary(w)
    d = alpha-beta
    slope = 3*alpha
    enforce = .25+.75*w
    a = np.array([[0., -slope*sx], [3*d*sw, 0.]])
    b = np.array([[0., 0.], [0., -gain*d*enforce*sx]])
    quadratic = np.zeros((2, 3, 3))
    quadratic[0, 1, 1] = -slope*sx*(1-2*x)
    quadratic[1, 0, 0] = 3*d*sw*(1-2*w)
    quadratic[1, 2, 2] = -gain*d*enforce*sx*(1-2*x)
    quadratic[1, 0, 2] = quadratic[1, 2, 0] = -.75*gain*d*sw*sx

    def cubic(q, r, s):
        same_x = -gain*d*enforce*sx*(1-6*sx)*q[2]*r[2]*s[2]
        same_w = 3*d*sw*(1-6*sw)*q[0]*r[0]*s[0]
        mixed_wwx = -gain*d*.75*sw*(1-2*w)*sx*(
            q[2]*r[0]*s[0]+q[0]*r[2]*s[0]+q[0]*r[0]*s[2])
        mixed_wxx = -gain*d*.75*sw*sx*(1-2*x)*(
            q[0]*r[2]*s[2]+q[2]*r[0]*s[2]+q[2]*r[2]*s[0])
        return np.array([-slope*sx*(1-6*sx)*q[1]*r[1]*s[1],
                         same_x+same_w+mixed_wwx+mixed_wxx])

    def bilinear(q, r):
        return np.einsum("ijk,j,k->i", quadratic, q, r)

    def lift(v, lam):
        return np.r_[v, v[1]*np.exp(-lam*tau)]

    def characteristic(lam):
        return lam*np.eye(2)-a-b*np.exp(-lam*tau)

    lam = 1j*omega
    q = np.array([a[0, 1]/lam, 1.])
    left = np.array([a[1, 0]/lam, 1.])
    delta_prime = np.eye(2)+tau*b*np.exp(-lam*tau)
    assert np.linalg.norm(left@characteristic(lam)) < 1e-12
    assert np.linalg.norm(characteristic(lam)@q) < 1e-12
    q_lift = lift(q, lam)
    h11 = np.linalg.solve(characteristic(0), bilinear(q_lift, q_lift.conj()))
    h20 = np.linalg.solve(characteristic(2*lam), bilinear(q_lift, q_lift))
    forcing = (cubic(q_lift, q_lift, q_lift.conj())/2
               + bilinear(q_lift, lift(h11, 0))
               + bilinear(q_lift.conj(), lift(h20, 2*lam))/2)
    return (left@forcing/(left@delta_prime@q)).real


def three_dimensional_jacobian(beta):
    w, x, c = .5, .75, 1/3
    enforce = .625
    ac = .5
    return np.array([
        [0, -binary(w)*2.4, -binary(w)*(.75*ac-.05)],
        [binary(x)*3*(.8-beta), 0, 0],
        [binary(c)*3*(ac-.1), 0, -binary(c)*2*enforce*(ac-.1)],
    ])


def first_hopf_3d(beta, gain):
    a = three_dimensional_jacobian(beta)
    p = np.poly(a)
    q = gain*binary(.75)*(.8-beta)*.625*np.poly(a[np.ix_([0, 2], [0, 2])])
    if gain == 0:
        return np.inf, None, None
    _, p2, p1, p0 = p
    q2, q1, q0 = q
    magnitude = [1, p2*p2-2*p1-q2*q2,
                 p1*p1-2*p0*p2-q1*q1+2*q0*q2, p0*p0-q0*q0]
    candidates = []
    for squared in np.roots(magnitude):
        if abs(squared.imag) < 1e-9 and squared.real > 0:
            omega = np.sqrt(squared.real)
            lam = 1j*omega
            ratio = -np.polyval(p, lam)/np.polyval(q, lam)
            assert abs(abs(ratio)-1) < 1e-8
            tau = (-np.angle(ratio) % (2*np.pi))/omega
            crossing = (lam*np.polyval(q, lam)*ratio/(
                np.polyval(np.polyder(p), lam)+(np.polyval(np.polyder(q), lam)
                                               -tau*np.polyval(q, lam))*ratio)).real
            assert abs(np.polyval(p, lam)+np.polyval(q, lam)*np.exp(-lam*tau)) < 1e-9
            candidates.append((tau, omega, crossing))
    return min(candidates, default=(np.inf, None, None))


def h4():
    result = h4_cost()
    delay, lam = sp.symbols("E lambda")
    ag, ac, bw, bc, d, k = sp.symbols("a_w a_c b_w b_c d_c b", positive=True)
    present = sp.Matrix([[0, -ag, -ac], [bw, 0, 0], [bc, 0, -d]])
    selector = sp.diag(0, k, 0)
    exact_p = sp.factor((lam*sp.eye(3)-present).det())
    exact_q = sp.factor(sp.expand((lam*sp.eye(3)-present+selector*delay).det()).coeff(delay))
    exact_equal(exact_q, k*(lam*(lam+d)+ac*bc))
    rows = []
    for x, w, alpha, frac, gain in itertools.product(
            (.05, .15, .3, .5, .75, .9, .97), (.03, .12, .3, .5, .75, .92, .98),
            (.35, .65, .9), (.03, .25, .60, .9), (.05, .2, 1, 4, 16, 48)):
        beta = alpha*frac
        omega, tau, crossing, dk, db = hopf_2d(w, x, alpha, beta, gain, fixed_cost=True)
        l1 = normal_form_2d(w, x, alpha, beta, gain, omega, tau)
        rows.append((w, x, alpha, beta, gain, omega, tau, crossing, dk, db, l1))
    rows = np.array(rows)
    sample = hopf_2d(.5, .75, .8, .2, 4)
    assert sample[3] < 0 < sample[4]
    step = 1e-7
    full = {}
    for gain in (0, 1, 4, 12):
        tau, omega, crossing = first_hopf_3d(.2, gain)
        full[str(gain)] = {"tau": tau if np.isfinite(tau) else None, "omega": omega, "crossing": crossing}
        if gain:
            full[str(gain)]["d_tau_d_gain_fd"] = (
                first_hopf_3d(.2, gain+step)[0]-first_hopf_3d(.2, gain-step)[0])/(2*step)
            full[str(gain)]["d_tau_d_beta_fd_reanchored"] = (
                first_hopf_3d(.2+step, gain)[0]-first_hopf_3d(.2-step, gain)[0])/(2*step)
    numerics = []
    moderate_negative = rows[(rows[:, 0] == .12) & (rows[:, 1] == .75)
                             & (rows[:, 2] == .9) & (rows[:, 3] == .225) & (rows[:, 4] == 4)][0]
    for val in [rows[np.argmin(rows[:, 9])], rows[np.argmax(rows[:, 9])],
                moderate_negative,
                rows[np.argmin(rows[:, 10])], rows[np.argmax(rows[:, 10])]]:
        w, x, alpha, beta, gain = val[:5]
        e = .25+.75*w
        tau_beta = []
        for new_beta in (beta-step, beta+step):
            alternative_w = (e*(alpha-beta)/(alpha-new_beta)-.25)/.75
            tau_beta.append(hopf_2d(alternative_w, x, alpha, new_beta, gain)[1])
        fd_beta = (tau_beta[1]-tau_beta[0])/(2*step)
        assert np.isclose(fd_beta, val[9], rtol=1e-5, atol=1e-7), (val, fd_beta)
        numerics.append({"row": val, "d_tau_d_beta_finite_difference": fd_beta})
    result.update({
        "verdict": "QUALIFIED", "two_dimensional_sample": list(sample),
        "two_dimensional_sample_l1": normal_form_2d(.5, .75, .8, .2, 4, *sample[:2]),
        "grid_columns": ["w", "x", "alpha", "beta", "gain", "omega", "tau", "crossing",
                         "d_tau_d_gain", "d_tau_d_beta_fixed_cost", "cubic_radial_l1"],
        "grid_count": len(rows), "l1_positive_count": int(np.count_nonzero(rows[:, 10] > 0)),
        "d_tau_d_beta_negative_count": int(np.count_nonzero(rows[:, 9] < 0)),
        "extremes_with_fd": numerics,
        "general_5D_characteristic": "det(lambda*I-A0-A1*exp(-lambda*tau))",
        "pinned_c_5D_characteristic": "(lambda-lambda_c)*(lambda-lambda_y)*(lambda-lambda_z)*(lambda**2+b*lambda*exp(-lambda*tau)+c)",
        "pinned_c_transverse_stable": "C_c=2, F_c=4, alpha_c=1/2, beta_c=1/10 gives lambda_c<=-2/5; lambda_y<0 and lambda_z<0 under the positive audit gap.",
        "face_5D_characteristic": "(lambda-lambda_y)*(lambda-lambda_z)*(P(lambda)+Q(lambda)*exp(-lambda*tau))",
        "face_P": exact_p, "face_Q": exact_q, "face_5D_crossings": full,
        "face_k0_eigenvalues": np.linalg.eigvals(three_dimensional_jacobian(.2)),
    })
    return result


def welfare_trajectories(beta, delay, initial, gains, dt=0.005, horizon=20):
    """RK4 with cubic interpolation in a continuous fractional-delay history.

    For positive delay this experiment uses delay >= 3*dt, so each stage only
    interpolates accepted nodes. The zero-delay branch uses its own RK stage.
    """
    assert delay == 0 or delay >= 3*dt
    count = round(horizon/dt)
    states = np.empty((count+1, len(gains), 3))
    states[0] = initial
    initial = np.asarray(initial)
    cw = 4*.625*(.8-beta)

    def history(index):
        if index <= 0:
            return initial[1]
        low = int(index)
        f = index-low
        if low == 0:
            return (1-f)*initial[1]+f*states[1, :, 1]
        return (-f*(f-1)*(f-2)*states[low-1, :, 1]/6
                +(f+1)*(f-1)*(f-2)*states[low, :, 1]/2
                -(f+1)*f*(f-2)*states[low+1, :, 1]/2
                +(f+1)*f*(f-1)*states[low+2, :, 1]/6)

    def rhs(s, delayed):
        w, x, c = s.T
        enforce = .25+.75*w
        fine = np.clip(4+gains*(.75-delayed), 0, 16)
        return binary(s)*np.column_stack([
            2.4*(1-x)+.325*(1-c)-(.60+.325*2/3),
            enforce*(.8-beta)*fine-cw,
            enforce*.4*(4+2*(1/3-c))-1,
        ]), fine

    fines = np.empty(states.shape[:2])
    for i, s in enumerate(states[:-1]):
        delayed = None if delay == 0 else [history(i+j-delay/dt) for j in (0, .5, 1)]
        k1, fines[i] = rhs(s, s[:, 1] if delayed is None else delayed[0])
        s2 = s+dt*k1/2
        k2, _ = rhs(s2, s2[:, 1] if delayed is None else delayed[1])
        s3 = s+dt*k2/2
        k3, _ = rhs(s3, s3[:, 1] if delayed is None else delayed[1])
        s4 = s+dt*k3
        k4, _ = rhs(s4, s4[:, 1] if delayed is None else delayed[2])
        states[i+1] = s+dt*(k1+2*k2+2*k3+k4)/6
    s = states[-1]
    _, fines[-1] = rhs(s, s[:, 1] if delay == 0 else history(count-delay/dt))
    assert np.min(states) >= 0 and np.max(states) <= 1
    w, x, c = states.transpose(2, 0, 1)
    enforce = .25+.75*w
    f_c = 4+2*(1/3-c)
    welfare = -4*(1-x)-3*(1-c)-cw*x-c-(.60+.325*2/3)*w
    fp = beta*enforce*x*fines+.1*enforce*c*f_c
    return welfare, fp, np.maximum(np.max(beta*enforce*fines, axis=0),
                                   np.max(.1*enforce*f_c, axis=0))


def h5():
    s, k, f0, lower, upper, weight = sp.symbols("x_star k F_0 F_min F_max mu", real=True)
    steady_fine = sp.Min(upper, sp.Max(lower, f0+k*(s-s)))
    exact_equal(sp.diff(-weight*steady_fine*s, k))
    optimal = {}
    nonconcave = None
    multi_peak = None
    summaries = []
    gains = np.linspace(0, 12, 81)
    margin, fp_bound = .1, 3.
    for beta, delay, initial in itertools.product(
            (.05, .22, .45), (0., .47, .93, 2.1, 3.2),
            ((.25, .24, .32), (.7, .89, .65), (.8, .35, .75))):
        def slack(gain):
            return (1-margin)*first_hopf_3d(beta, gain)[0]-delay

        safe = np.array([slack(gain) for gain in gains])
        assert safe[0] > 0
        assert not np.any((safe[:-1] < 0) & (safe[1:] >= 0))
        ub = 12. if safe[-1] >= 0 else brentq(slack, gains[np.flatnonzero(safe < 0)[0]-1],
                                             gains[np.flatnonzero(safe < 0)[0]])
        grid = np.unique(np.r_[gains[gains < ub-1e-10], ub])
        welfare, fp, fp_max = welfare_trajectories(beta, delay, initial, grid)
        feasible = fp_max <= fp_bound
        for r in (.015, .15, .7):
            discount = np.exp(-r*np.arange(len(welfare))*.005)[:, None]
            a = np.trapezoid(discount*welfare, dx=.005, axis=0)
            b = np.trapezoid(discount*fp, dx=.005, axis=0)
            for mu in (0., .2, .8, 2., 5., 12., 40.):
                vals = a-mu*b
                valid = np.flatnonzero(feasible)
                idx = valid[np.argmax(vals[valid])]
                eps = 1e-7
                slopes = np.diff(vals)/np.diff(grid)
                pair = feasible[:-1] & feasible[1:]
                extrema = np.flatnonzero(pair[:-1] & pair[1:] & (slopes[:-1] > eps) & (slopes[1:] < -eps))+1
                convex = np.flatnonzero(pair[:-1] & pair[1:] & (np.diff(slopes) > eps))+1
                if idx == 0:
                    shape = "zero"
                elif idx == len(grid)-1:
                    shape = "delay_boundary" if ub < 12 else "statutory_gain_boundary"
                elif idx in extrema:
                    shape = "interior"
                else:
                    shape = "false_penalty_constraint_grid"
                row = {"beta": beta, "delay": delay, "initial": initial, "r": r, "mu": mu,
                       "optimum_grid_gain": grid[idx], "J_grid": vals[idx], "classification": shape,
                       "upper_gain": ub, "peak_count": len(extrema), "positive_curvature_count": len(convex),
                       "left_slope": slopes[idx-1] if idx else None,
                       "right_slope": slopes[idx] if idx < len(slopes) else None}
                row["endpoint_local_maxima"] = [
                    float(grid[i]) for i, slope in [(0, -slopes[0]), (len(grid)-1, slopes[-1])]
                    if feasible[i] and slope > eps
                ]
                summaries.append(row)
                if shape not in optimal and (shape != "delay_boundary" or slopes[-1] > eps):
                    optimal[shape] = row.copy()
                if len(convex) and nonconcave is None:
                    j = convex[np.argmax(np.diff(slopes)[convex-1])]
                    nonconcave = row | {"witness_k": grid[j-1:j+2], "witness_J": vals[j-1:j+2]}
                if len(extrema) > 1 and multi_peak is None:
                    multi_peak = row | {"local_peaks": grid[extrema], "peak_J": vals[extrema]}

    def evaluate(row, grid, dt):
        w, fp, fp_peak = welfare_trajectories(row["beta"], row["delay"], row["initial"], grid, dt)
        disc = np.exp(-row["r"]*np.arange(len(w))*dt)[:, None]
        return np.trapezoid(disc*(w-row["mu"]*fp), dx=dt, axis=0), fp_peak

    for row in optimal.values():
        gain = row["optimum_grid_gain"]
        grid = np.unique(np.r_[max(0, gain-.15), gain, min(row["upper_gain"], gain+.15)])
        if row["classification"] == "interior":
            objective = lambda g: -evaluate(row, np.array([g]), .005)[0][0]
            local = minimize_scalar(objective, bounds=(grid[0], grid[-1]), method="bounded",
                                    options={"xatol": 1e-5})
            assert local.success
            grid = np.unique(np.r_[grid, local.x, local.x-.005, local.x+.005])
            row["refined_gain"] = local.x
        fine, fp_peak = evaluate(row, grid, .0025)
        coarse, _ = evaluate(row, grid, .005)
        row["confirmation"] = {"gains": grid, "J_fine": fine, "fp_max": fp_peak,
                               "halved_dt_error_inf": np.max(abs(fine-coarse))}
        if row["classification"] == "delay_boundary":
            near = np.array([gain-.002, gain-.001, gain])
            values, _ = evaluate(row, near, .0025)
            objective_slope = (3*values[2]-4*values[1]+values[0])/.002
            constraint_slope = (1-margin)*(
                first_hopf_3d(row["beta"], gain+.001)[0]
                - first_hopf_3d(row["beta"], gain-.001)[0])/.002
            assert objective_slope > 0 > constraint_slope
            row["delay_KKT"] = {"objective_slope": objective_slope, "slack_slope": constraint_slope,
                                "multiplier": -objective_slope/constraint_slope}
    if nonconcave:
        fine, _ = evaluate(nonconcave, nonconcave["witness_k"], .0025)
        left, mid, right = nonconcave["witness_k"]
        gap = fine[0]+(mid-left)/(right-left)*(fine[2]-fine[0])-fine[1]
        assert gap > 0
        nonconcave["fine_J"] = fine
        nonconcave["concavity_violation"] = gap
    if multi_peak:
        peaks = multi_peak["local_peaks"]
        local_grid = np.unique(np.r_[peaks-.15, peaks, peaks+.15])
        fine, _ = evaluate(multi_peak, local_grid, .0025)
        multi_peak["fine_confirmation"] = np.column_stack((local_grid, fine))
        refined = []
        for peak in peaks:
            objective = lambda gain: -evaluate(multi_peak, np.array([gain]), .005)[0][0]
            fit = minimize_scalar(objective, bounds=(peak-.15, peak+.15), method="bounded",
                                  options={"xatol": 1e-5})
            assert fit.success
            grid = np.array([fit.x-.025, fit.x, fit.x+.025])
            values, fp_peak = evaluate(multi_peak, grid, .0025)
            assert values[1] > max(values[0], values[2]) and max(fp_peak) < fp_bound
            refined.append({"gain": fit.x, "local_grid": grid, "J_fine": values, "fp_max": fp_peak})
        multi_peak["refined_local_peaks"] = refined
    return {"verdict": "QUALIFIED", "steady_gain_derivative": sp.diff(steady_fine, k),
            "settings": {"dt": .005, "horizon": 20, "margin": margin, "gain_max": 12,
                         "false_penalty_cap": fp_bound, "budget_cap": 1,
                         "steady_budget_use": .5*(.60+.325*2/3),
                         "fine_bounds": [0, 16], "lambda_water": 4, "lambda_copyright": 3,
                         "false_penalty_deadweight": "psi(F)=F"},
            "example_by_shape": optimal, "nonconcavity": nonconcave, "multi_peak": multi_peak,
            "endpoint_and_interior_peak_scenarios": sum(
                r["peak_count"] > 0 and len(r["endpoint_local_maxima"]) > 0 for r in summaries),
            "scenario_count": len(summaries), "grid_summaries": summaries}


def e2():
    a, b, e, q, h, w, xi, c, limit = sp.symbols("alpha beta e q h w xi C L", positive=True)
    fmin, fmax = sp.symbols("F_min F_max", positive=True)
    sanction = {"I": (a-b)*q, "II": a*q-b*e}
    false = {"I": b*q, "II": b*e}
    q_at_review = e*(1-h)+w*xi*h
    requirements = {
        "I": [c/((a-b)*fmax), limit/(b*fmin)],
        "II": [(b*e+c/sp.Min(fmax, limit/(b*e)))/a, sp.oo],
    }
    roots = {key: sp.solve(q_at_review-interval[0], xi)[0] for key, interval in requirements.items()}
    for key in sanction:
        exact_equal((a*q/false[key]-1-c/limit)*false[key], sanction[key]-c*false[key]/limit)

    def feasible(a, b, e, q, c, l, f_min, f_max, kind):
        false_probability = b*(q if kind == "I" else e)
        gap = a*q-false_probability
        if gap <= 0:
            return {"feasible": False, "gap": gap, "false_probability": false_probability}
        lower = max(f_min, c/gap)
        upper = min(f_max, l/false_probability) if false_probability > 0 else f_max
        return {"feasible": lower <= upper, "gap": gap, "false_probability": false_probability,
                "fine_interval": [lower, upper]}

    cases = {
        "LR_pass_but_statutory_fine_fails": feasible(.8, .2, .3, .3, 1, .5, 0, 4, "I"),
        "honest_but_technically_infeasible": feasible(.68, .55, 1, 1, 1, .5, 0, 4, "I"),
        "selective_collusion_fails": feasible(.8, .2, 1, .4, 1, .5, 0, 4, "II"),
        "selective_collusion_restored": feasible(.8, .2, 1, .75, 1, .5, 0, 4, "II"),
        "review_without_raising_signal_accuracy": feasible(.8, .2, 1, 1, 1, .5, 0, 4, "II"),
    }
    assert [v["feasible"] for v in cases.values()] == [False, False, False, True, True]
    witness = {a: R(4, 5), b: R(1, 5), e: 1, h: R(3, 5), w: 1,
               c: 1, limit: R(1, 2), fmax: 4}
    review_min = sp.simplify(roots["II"].subs(witness))
    exact_equal(review_min, R(7, 12))
    return {"verdict": "QUALIFIED", "static_feasibility": "Delta>0 and max(F_min,C/Delta)<=min(F_max,L/B) for B>0",
            "likelihood_ratios": {key: sp.cancel(a*q/v) for key, v in false.items()},
            "review_q_intervals": requirements, "xi_at_lower_q": roots,
            "minimum_alpha_II": (b*e+c/sp.Min(fmax, limit/(b*e)))/q,
            "minimum_alpha_I": b+c/sp.Min(q*fmax, limit/b),
            "review_restoration_witness": {"starting_q": R(2, 5), "xi_min": review_min,
                                           "minimum_alpha_at_q_2_over_5": R(3, 2)},
            "cases": cases}


def e3():
    t, g, m_clean, m_att = sp.symbols("threshold gamma mu_clean mu_att", real=True)
    density = lambda x: sp.exp(-x**2/2)/sp.sqrt(2*sp.pi)
    cdf = lambda x: (1+sp.erf(x/sp.sqrt(2)))/2
    alpha = cdf(t)
    beta = (1-g)*cdf(t-m_clean)+g*cdf(t-m_att)
    exact_equal(sp.diff(alpha-beta, t), density(t)-(1-g)*density(t-m_clean)-g*density(t-m_att))
    test = 2.
    attacked = .65
    fpr_fixed = ndtri(.99)
    nodes, quadrature = np.polynomial.legendre.leggauss(40)
    horizon, rate, initial, cw, harm, fp_bound, fmax = 10, .15, .3, .65, 3., .8, 8.
    times = (nodes+1)*horizon/2
    weights = quadrature*np.exp(-rate*times)*horizon/2
    logit_initial = np.log(initial/(1-initial))

    def rates(threshold, attack):
        return ndtr(threshold), (1-attack)*ndtr(threshold-test)+attack*ndtr(threshold-attacked)

    def conditional(threshold, attack, fp_weight, loss_cap):
        a, b = rates(threshold, attack)
        lower, upper = cw/(a-b), min(fmax, loss_cap/b)
        if lower > upper+1e-12:
            return -np.inf, None
        lower = min(lower, upper)

        def welfare(fine):
            x = 1/(1+np.exp(-(logit_initial+((a-b)*fine-cw)*times)))
            return float(weights@(-harm+(harm-cw-fp_weight*b*fine)*x))

        fit = minimize_scalar(lambda fine: -welfare(fine), bounds=(lower, upper), method="bounded")
        assert fit.success
        return max((welfare(fine), fine) for fine in (lower, fit.x, upper))

    scans = []
    for loss_cap, attack, mu in itertools.product((fp_bound, 8.), (0., .2, .5, .8), (0., .4, 1.5, 5., 14.)):
        youden = minimize_scalar(lambda q: -np.subtract(*rates(q, attack)),
                                 bounds=(-4, 6), method="bounded").x
        grid = np.linspace(-4, 6, 401)
        j = np.array([conditional(q, attack, mu, loss_cap)[0] for q in grid])
        idx = np.argmax(j)
        assert np.isfinite(j[idx])
        fit = minimize_scalar(lambda q: -conditional(q, attack, mu, loss_cap)[0],
                              bounds=(grid[idx-1], grid[idx+1]), method="bounded")
        threshold = fit.x if fit.success and -fit.fun >= j[idx] else grid[idx]
        optimum, fine = conditional(threshold, attack, mu, loss_cap)
        tech, _ = conditional(youden, attack, mu, loss_cap)
        fixed, _ = conditional(fpr_fixed, attack, mu, loss_cap)
        a, b = rates(threshold, attack)
        scans.append({"attack": attack, "mu": mu, "false_penalty_cap": loss_cap,
                      "social_threshold": threshold, "fine": fine, "J": optimum,
                      "youden": youden, "fixed_fpr_threshold": fpr_fixed, "gap_from_youden": threshold-youden,
                      "gap_from_fixed_fpr": threshold-fpr_fixed, "alpha": a, "beta": b,
                      "technical_youden_J": tech if np.isfinite(tech) else None,
                      "fixed_fpr_J": fixed if np.isfinite(fixed) else None})
    return {"verdict": "QUALIFIED", "normal_means": [0, test, attacked], "common_sigma": 1,
            "alpha_and_beta": [alpha, beta], "youden_derivative": sp.diff(alpha-beta, t),
            "prototype": {"T": horizon, "r": rate, "x_initial": initial, "C": cw, "harm": harm,
                          "fp_bound": fp_bound, "F_max": fmax, "gain": 0, "w": 1, "z": 1},
            "economic_FOC": "I'(v)*F*(alpha'-beta')*(harm-C-mu*beta*F)-mu*F*beta'*I(v)=0",
            "scenarios": scans}


def e4():
    x, z, alpha, beta, eta, xi, k, f0, ref, cost, a0, a1 = sp.symbols(
        "x z alpha beta eta xi k F0 ref C a0 a1", real=True)
    h = eta*(1-z)
    report = {"I": (1-h)*(alpha*(1-x)+beta*x),
              "II": (1-h)*alpha*(1-x)+beta*x}
    delta = {"I": (alpha-beta)*(1-h+xi*h), "II": alpha*(1-h+xi*h)-beta}
    derivatives = {name: [sp.factor(sp.diff(v, s)) for s in (x, z)] for name, v in report.items()}
    current_jac = {name: [[0, binary(x)*f0*sp.diff(d, z)], [binary(z)*a1, 0]]
                   for name, d in delta.items()}
    delayed_jac = {name: [[binary(x)*d*k*v for v in derivatives[name]], [0, 0]]
                   for name, d in delta.items()}
    signal, observed, confirmed = sp.symbols("S R q_review", real=True)
    exact_equal(observed+confirmed*(signal-observed)/confirmed, signal)
    state = (x, z)
    experiments = [
        ("reverse_report_sign", "II", {alpha: R(4, 5), beta: R(3, 10), eta: 1, xi: R(7, 10),
                                      k: 4, f0: 4, cost: R(32, 25), a0: R(1, 2), a1: -1},
         {x: R(1, 2), z: R(1, 4)}, [(.51, .26)]),
        ("new_bistability", "I", {alpha: R(4, 5), beta: R(1, 5), eta: R(4, 5), xi: R(1, 2),
                                  k: 4, f0: 4, cost: R(7, 5), a0: -R(1, 2), a1: 1},
         {x: 1, z: 1}, [(.05, .08), (.95, .92)]),
    ]
    out = {}
    for label, kind, pars, target, starts in experiments:
        report_eq = report[kind].subs(pars | target)
        true_eq = 1-target[x]
        compare = {}
        for channel, observation, anchor in [
            ("report", report[kind], report_eq), ("truth", 1-x, true_eq),
        ]:
            rhs = sp.Matrix([binary(x)*(delta[kind]*(f0+k*(observation-anchor))-cost),
                             binary(z)*(a0+a1*x)]).subs(pars)
            assert rhs.subs(target) == sp.zeros(2, 1)
            jac = rhs.jacobian(state)
            spectrum = [complex(v) for v in jac.subs(target).eigenvals(multiple=True)]
            corners = {str((i, j)): [complex(v) for v in jac.subs({x: i, z: j}).eigenvals(multiple=True)]
                       for i, j in itertools.product((0, 1), repeat=2)}
            fn = sp.lambdify([state], rhs, "numpy")
            transients = []
            for start in starts:
                tr = integrate(lambda v: fn(v).ravel(), start, np.linspace(0, 160, 161))
                transients.append({"start": start, "end": tr[-1], "sampled_every_10": tr[::10]})
            compare[channel] = {"target_jacobian": jac.subs(target).tolist(), "target_eigenvalues": spectrum,
                                "corner_eigenvalues": corners, "trajectories": transients}
        out[label] = {"structure": kind, "parameters": {str(s): v for s, v in pars.items()},
                      "target": {str(s): v for s, v in target.items()}, "comparison": compare}
    assert max(v.real for v in out["reverse_report_sign"]["comparison"]["report"]["target_eigenvalues"]) > 0
    assert max(v.real for v in out["reverse_report_sign"]["comparison"]["truth"]["target_eigenvalues"]) < 0
    # A uniform search holds the same equilibrium for both observation rules.
    grid = []
    for suppress, review, honest, alarm, gain in itertools.product(
            (.5, .8, 1.), (.25, .55, .85), (.05, .25, .65), (.15, .32, .52), (1., 4., 10.)):
        pars = {alpha: .8, beta: alarm, eta: suppress, xi: review, k: gain,
                f0: 4., a0: .5, a1: -1.}
        point = {x: .5, z: honest}
        d = float(delta["II"].subs(pars | point))
        if d <= 0:
            continue
        effects = [float(expr.subs(pars | point)) for expr in derivatives["II"]]
        h_x = .25*d*gain*effects[0]
        h_z = .25*(4*.8*suppress*(1-review)+d*gain*effects[1])
        abscissa = np.linalg.eigvals([[h_x, h_z], [-binary(honest), 0]]).real.max()
        grid.append({"eta": suppress, "xi": review, "z": honest, "beta": alarm, "gain": gain,
                     "positive_sanction_gap": d, "report_abscissa": abscissa})
    return {"verdict": "VERIFIED", "report_derivatives_x_z": derivatives,
            "closed_loop": "x'=x(1-x)[Delta(z)*(F0+k*(v_hat(t-tau)-ref))-C]; z'=z(1-z)*(a0+a1*x)",
            "jacobians_at_unclipped_interior_target": {"current": current_jac, "delay": delayed_jac},
            "unbiased_signal": "R + I(sampled suppressed alert with S=1,R=0)/(w*xi)",
            "grid_size": len(grid), "grid_instability_count": sum(row["report_abscissa"] > 1e-10 for row in grid),
            "grid": grid, "counterexamples": out}


def main():
    start = perf_counter()
    np.random.seed(42)
    results = protocol_and_closure()
    log_q = results.pop("log_Q")
    for name, run in (("H2", h2), ("H4", h4), ("H5", h5), ("E2", e2), ("E3", e3), ("E4", e4)):
        section = perf_counter()
        results[name] = run()
        print(f"{name}: {perf_counter()-section:.2f} s", flush=True)
    results["H3"], results["E1"] = h3_and_e1(log_q)
    results["prioritization"] = {
        "scale": "1 to 5; originality_risk 5 means high overlap risk. Scores are reviewer judgments.",
        "scores": {"E2": [5, 5, 4, 3], "E4": [4, 5, 5, 4], "E1": [5, 4, 3, 5], "E3": [3, 4, 2, 5]},
        "columns": ["mathematical_depth_and_parsimony", "economic_interpretability",
                    "counterintuitiveness", "originality_risk"],
        "ranking": ["E2", "E4", "E1", "E3"],
    }
    meta = {"python": sys.executable, "versions": {"sympy": sp.__version__, "numpy": np.__version__,
                                                    "scipy": scipy.__version__},
            "platform": platform.platform(), "numerical_device": "CPU float64",
            "seed": 42, "seconds_before_serializing": perf_counter()-start,
            "spec_sha256": hashlib.sha256((V2/"SPEC_v2.md").read_bytes()).hexdigest(),
            "prompt_sha256": hashlib.sha256((V2/"PROMPTS"/"round1_codex_audit.md").read_bytes()).hexdigest(),
            "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    output = V2/"outputs"/"sympy_audit_results.json"
    data = json.dumps({"run": meta, **results}, default=plain, allow_nan=False,
                      ensure_ascii=False, indent=2)
    output.write_text(data+"\n", encoding="utf-8")
    print(f"{output} ({output.stat().st_size} bytes); {perf_counter()-start:.2f} s")


if __name__ == "__main__":
    main()
