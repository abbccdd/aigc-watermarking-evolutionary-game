"""Verify the six v1.2 results against SPEC.md using exact and interval algebra."""

import hashlib
import json
import re
from pathlib import Path

import mpmath as mp
import sympy as sp


R = sp.Rational
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CHECKS = {}
w, x, y, z, xd, Cp = sp.symbols('w x y z x_d C_p', real=True)
k = sp.Symbol('k_p', positive=True)
gamma = sp.Symbol('gamma_a', real=True)
q, mu = sp.symbols('q mu', real=True)
cost_crit = R(172, 15)
w_crit = R(7, 15)
x_star = R(4, 5)


def check(label, condition):
    if not condition:
        raise AssertionError(label)
    CHECKS[label] = True


def same(label, actual, expected=0):
    difference = actual - expected
    if isinstance(difference, sp.MatrixBase):
        condition = all(sp.simplify(entry) == 0 for entry in difference)
    else:
        condition = sp.simplify(difference) == 0
    check(label, condition)


def read_model():
    source = (ROOT / 'SPEC.md').read_bytes()
    table = dict(re.findall(r'^\| \$([A-Za-z_]+)\$ \| [^|]+ \| `([\d.]+)`',
                            source.decode('utf-8-sig'), re.MULTILINE))
    p = {name: R(value) for name, value in table.items()}
    check('SPEC benchmark table', p == dict(zip(
        ('C_g', 'L_g', 'F_a', 'S_a', 'S_y', 'C_p', 'M_p', 'D_p', 'B', 'C_y', 'C_a', 'L_a'),
        (4, 14, 10, 2, 2, 12, 4, 8, 3, 3, 5, 6), strict=True)))
    cg, lg, fa, sa, sy, _, market, damages, bribe, cy, ca, la = (
        p[name] for name in ('C_g', 'L_g', 'F_a', 'S_a', 'S_y', 'C_p', 'M_p', 'D_p', 'B', 'C_y', 'C_a', 'L_a'))
    fp = 16 + k * (x_star - xd)
    # Payoff differences in §§2.3 and 3.1, with only the fine delayed in v1.1.
    delta = sp.Matrix([
        -cg - z*sa + (1-z)*fa + (1-x)*(fp + lg - y*sy),
        -Cp + w*fp + z*market + y*z*damages + (1-z)*bribe,
        -cy + (1-x)*(z*damages + w*sy),
        -ca + w*(sa + fa) - (1-x)*bribe + y*(1-x)*la,
    ])
    f = sp.Matrix([s*(1-s)*d for s, d in zip((w, x, y, z), delta)])
    return {'sha256': hashlib.sha256(source).hexdigest(), 'benchmark': p,
            'fine_current': fp.subs(xd, x), 'payoff_differences_current': delta.subs(xd, x),
            'ode': f.subs(xd, x), 'dde': f}


def global_stability(model):
    fp = model['fine_current']
    ode = model['ode']
    face = ode.subs({y: 0, z: 1, Cp: 12})
    A = (x_star-x)*(30+k*(1-x))
    same('1 invariant face and restricted vector field', face,
         sp.Matrix([w*(1-w)*A, x*(1-x)*(w*fp-8), 0, 0]))
    gain = sp.Symbol('K', real=True)
    real_fp = fp.subs(k, gain)
    endpoints = [real_fp.subs(x, endpoint) for endpoint in (0, 1)]
    same('1 affine interpolation of fine', real_fp, (1-x)*endpoints[0]+x*endpoints[1])
    real_domain = sp.reduce_inequalities([entry >= 0 for entry in endpoints], gain)
    pos_domain = sp.reduce_inequalities([gain >= 0, *[entry >= 0 for entry in endpoints]], gain)
    check('1 exact positivity domains', real_domain.as_set() == sp.Interval(-20, 80)
          and pos_domain.as_set() == sp.Interval(0, 80))
    distance = sp.Symbol('d', positive=True)
    same('1 interior fine is positive even at gain endpoint', fp-(16-k/5), k*(1-x))
    check('1 fine strict positivity certificate', (k*distance).is_positive)

    vw = -sp.log(4*w*(1-w))/2
    vw_prime = (w-R(1, 2))/(w*(1-w))
    same('1 normalized regulator primitive', vw.subs(w, R(1, 2)))
    same('1 regulator primitive derivative', vw.diff(w), vw_prime)
    same('1 strict regulator positivity certificate', 1-4*w*(1-w), (2*w-1)**2)
    regulator_limits = [sp.limit(vw, w, endpoint, direction)
                        for endpoint, direction in ((0, '+'), (1, '-'))]
    check('1 regulator divergence on both sides', regulator_limits == [sp.oo, sp.oo])

    vx_prime = sp.factor(-A/(fp*x*(1-x)))
    same('1 platform primitive derivative', vx_prime, (x-x_star)*(30+k*(1-x))/(fp*x*(1-x)))
    same('1 platform normalization as a definite integral',
         sp.Integral(vx_prime, (x, x_star, x_star)).doit())
    check('1 platform derivative has sign of x minus x_star', (30+k*distance).is_positive
          and set(sp.solve(sp.together(vx_prime).as_numer_denom()[0], x)) == {x_star, (k+30)/k})
    # Take limits after canceling boundary factors, avoiding assumptions on k-80.
    lower = sp.cancel(x*vx_prime).subs(x, 0).factor()
    upper = sp.cancel((1-x)*vx_prime).subs(x, 1).factor()
    upper80 = sp.cancel((1-x)**2*vx_prime.subs(k, 80)).subs(x, 1)
    same('1 lower boundary pole coefficient', lower, -(k+30)/(k+20))
    same('1 regular upper boundary pole coefficient', upper, 30/(80-k))
    same('1 gain-80 fine and double pole', fp.subs(k, 80), 80*(1-x))
    check('1 all pole coefficients have the required strict signs',
          lower.is_negative and upper.subs(k, 80-distance).is_positive and upper80 == R(3, 40))
    lower_regular = sp.cancel(vx_prime-lower/x)
    upper_regular = sp.cancel(vx_prime-upper/(1-x))
    upper80_series = sp.series(vx_prime.subs({k: 80, x: 1-distance}), distance, 0, 0)
    check('1 simple poles leave regular remainders',
          0 not in sp.solve(sp.denom(lower_regular), x) and 1 not in sp.solve(sp.denom(upper_regular), x))
    same('1 endpoint next pole term', upper80_series.removeO(), R(3, 40)/distance**2-R(1, 10)/distance)

    vdot = -k*(30+k*(1-x))*(x-x_star)**2/(2*fp)
    same('1 exact orbital derivative', vw_prime*face[0]+vx_prime*face[1], vdot)
    # Its remaining factors are strictly positive on the admissible domain.
    check('1 dissipative zero-set sign certificate', (k*(30+k*distance)).is_positive)
    same('1 vector field on the dissipation zero set', face.subs(x, x_star),
         sp.Matrix([0, R(64, 25)*(w-R(1, 2)), 0, 0]))
    check('1 only invariant point on the zero set', sp.solve(face[1].subs(x, x_star), w) == [R(1, 2)])
    return {'face_field': face[:2], 'A': A, 'F_p': fp, 'unrestricted_real_gain_domain': real_domain,
            'nonnegative_gain_domain': pos_domain, 'V_w': vw, 'V_w_prime': vw_prime,
            'V_x': sp.Integral(vx_prime.subs(x, sp.Symbol('s')), (sp.Symbol('s'), x_star, x)),
            'V_x_prime': vx_prime, 'limits_V_w': regulator_limits,
            'V_x_prime_pole_coefficients': {'x_times_at_zero': lower, 'one_minus_x_times_at_one_k_lt_80': upper,
                                           'one_minus_x_squared_times_at_one_k_80': upper80},
            'V_x_prime_k_80_in_d_equals_1_minus_x': upper80_series, 'V_dot': vdot,
            'dissipation_zero_set': 'x=4/5', 'largest_invariant_subset_w_x': [R(1, 2), x_star]}


def transcritical(model):
    dw, dx = sp.symbols('dw dx', real=True)
    ode = model['ode']
    field = sp.Matrix([ode[0], ode[1], -ode[3]]).subs(
        {w: w_crit+dw, x: x_star+dx, y: 0, z: 1-q, Cp: cost_crit+mu})
    origin = {dw: 0, dx: 0, q: 0, mu: 0}
    jac = field.jacobian((dw, dx, q)).subs(origin)
    J, bq = jac[:2, :2], jac[:2, 2]
    trace, det = sp.factor(J.trace()), sp.factor(J.det())
    check('2 critical equilibrium and simple center', field.subs(origin) == sp.zeros(3, 1)
          and jac[2, :] == sp.zeros(1, 3) and trace.is_negative and det.is_positive)
    static_eigen = list(J.subs(k, 0).eigenvals())
    check('2 k=0 imaginary complementary pair', len(static_eigen) == 2
          and all(value.is_imaginary for value in static_eigen))
    h = (-J.inv()*bq).applyfunc(sp.factor)
    same('2 center tangent equation', J*h+bq, sp.zeros(2, 1))
    same('2 center tangent closed form', h, sp.Matrix([(29*k+150)/(16*(k+150)), 60/(k+150)]))
    same('2 benchmark center tangent', h.subs(k, 20), sp.Matrix([R(73, 272), R(6, 17)]))
    boundary = {dw: mu/16, dx: 0, q: 0}
    same('2 stationary boundary branch for all mu', field.subs(boundary), sp.zeros(3, 1))
    shifted = field[2].subs({dw: mu/16+h[0]*q, dx: h[1]*q}).expand()
    beta = sp.factor(shifted.coeff(q, 2).subs(mu, 0))
    coupling = shifted.coeff(q, 1).coeff(mu, 1)
    same('2 parameter coupling', coupling, -R(3, 4))
    same('2 exact reduced beta', beta, -3*(29*k+390)/(4*(k+150)))
    check('2 nondegenerate transcritical signs', beta.is_negative and coupling.is_negative)
    slope = sp.factor(-beta/coupling)
    same('2 benchmark beta and branch slope', sp.Matrix([beta, slope]).subs(k, 20),
         sp.Matrix([-R(291, 68), -R(97, 17)]))
    # Independent mixed-branch differentiation uses the three zero payoff differences.
    deltas = model['payoff_differences_current'].subs({y: 0, z: 1-q})
    mixed_w = sp.solve(deltas[3], w)[0]
    mixed_cp = sp.solve(deltas[1].subs(w, mixed_w), Cp)[0]
    mixed_xq = (-deltas[0].diff(q)/deltas[0].diff(x)).subs({q: 0, x: x_star})
    same('2 independent mixed equilibrium tangent', (mixed_cp.diff(q)+mixed_cp.diff(x)*mixed_xq)
         .subs({q: 0, x: x_star}), slope)
    lambda_y = ode[2].diff(y).subs({w: w_crit, x: x_star, y: 0, z: 1})
    check('2 full-system creator mode strictly stable', lambda_y.is_negative)
    return {'critical_equilibrium': [w_crit, x_star, 0, 1], 'C_p_crit': cost_crit,
            'J_wx': J, 'b_q': bq, 'trace_wx': trace, 'det_wx': det, 'lambda_y': lambda_y,
            'k_zero_eigenvalues_wx': static_eigen, 'center_tangent_w_x': h, 'center_parameter_tangent_w_x': [R(1,16), 0],
            'mu_q_coefficient': coupling, 'beta': beta, 'dC_p_dq': slope,
            'k20': {'h': h.subs(k, 20), 'beta': beta.subs(k, 20), 'dC_p_dq': slope.subs(k, 20)},
            'reduced_remainder': 'O(q^3, mu*q^2, mu^2*q)'}


def remedy(model):
    w_low, w_high, middle = R(7, 20), R(13, 20), R(1, 2)
    w_range = [w_low, w_high]
    same('3 exact cost interval image', sp.Matrix([4+16*endpoint for endpoint in w_range]),
         sp.Matrix([R(48, 5), R(72, 5)]))
    baseline = model['ode'][3].diff(z).subs({x: x_star, y: 0, z: 1})
    same('3 baseline sign change', baseline, -12*(w-w_crit))
    face_jac = model['ode'].jacobian((w, x, y, z)).subs({Cp: 4+16*w, x: x_star, y: 0, z: 1})
    wx = face_jac[:2, :2]
    same('3 face Hurwitz trace, determinant and creator mode',
         sp.Matrix([wx.trace(), wx.det(), face_jac[2, 2]]),
         sp.Matrix([-4*k*w/25, R(64, 25)*w*(1-w)*(30+k/5), (2*w-7)/5]))
    linear = baseline - gamma*w*(middle-w)
    low, high = (sp.solve(linear.subs(w, endpoint), gamma)[0] for endpoint in w_range)
    check('3 incompatible exact linear endpoint bounds', low == R(80, 3) and high == R(880, 39)
          and low > high and linear.diff(gamma).subs(w, w_low) < 0 < linear.diff(gamma).subs(w, w_high))
    surcharge = w*(middle-w)**2
    quadratic = baseline-gamma*surcharge
    gp = sp.Symbol('g', positive=True)
    check('3 strict upper-range signs including crossing and hinge',
          quadratic.subs({w: w_crit, gamma: gp}).is_negative and quadratic.subs(w, middle) == -R(2, 5)
          and baseline.subs(w, w_crit+gp).is_negative)
    G = sp.factor(baseline/surcharge)
    same('3 exact ratio criterion on lower interval', quadratic, surcharge*(G-gamma))
    derivative = sp.factor(G.diff(w))
    same('3 ratio derivative', derivative, 16*(60*w*w-42*w+7)/(5*w*w*(2*w-1)**3))
    roots = sp.solve(derivative, w)
    worst = R(7, 20)+sp.sqrt(21)/60
    check('3 unique interior critical point', roots == [R(7, 20)-sp.sqrt(21)/60, worst]
          and roots[0] < w_low < worst < w_crit)
    curvature = sp.simplify(G.diff(w, 2).subs(w, worst))
    gain_inf = sp.simplify(sp.radsimp(G.subs(w, worst)))
    endpoints = [G.subs(w, w_low), sp.limit(G, w, w_crit, '-')]
    same('3 exact supremum', gain_inf, (936+24*sp.sqrt(21))/5)
    check('3 maximum is strict and exceeds both endpoints', curvature < 0
          and endpoints == [R(1600, 9), 0] and all(gain_inf > endpoint for endpoint in endpoints))
    left, right = 10+gamma*(middle-w)**2, sp.Integer(10)
    one_sided = sp.Piecewise((left, w <= middle), (right, True))
    same('3 C0 matching and exact lower-branch identity', left.subs(w, middle), right)
    same('3 C1 matching with vanishing derivative', left.diff(w).subs(w, middle), right.diff(w))
    same('3 exact branch agreement and equality at hinge', one_sided.subs(w, middle-gp), left.subs(w, middle-gp))
    # Stability at equality is nonlinear: at the maximizer, the w derivative cancels.
    same('3 auditor derivative vanishes at threshold maximizer', quadratic.diff(w).subs({w: worst, gamma: gain_inf}))
    h_x = (12+gamma*(middle-w)**2)/(30+k/5)
    regulator_with_remedy = model['ode'][0].subs({y: 0, z: 1-q})+w*(1-w)*q*gamma*(middle-w)**2
    same('3 regulator row gives center tangent at equality',
         (regulator_with_remedy.diff(x)*h_x+regulator_with_remedy.diff(q)).subs({x: x_star, q: 0}))
    equal_beta = sp.factor((-3*h_x).subs({w: worst, gamma: gain_inf}))
    check('3 nonhyperbolic threshold attracts from the feasible side', equal_beta.is_negative)
    return {'w_interval': w_range, 'lambda_baseline': baseline, 'lambda_quadratic': quadratic,
            'linear_lower_bound_strict': low, 'linear_upper_bound_strict': high, 'G': G, 'G_prime': derivative,
            'G_critical_points': roots, 'w_worst': worst, 'C_p_worst': 4+16*worst, 'G_second_at_worst': curvature,
            'G_endpoints': endpoints, 'gamma_inf': gain_inf, 'one_sided_fine': one_sided,
            'decimal_values': {name: sp.N(value, 50) for name, value in (
                ('w_worst', worst), ('C_p_worst', 4+16*worst), ('gamma_inf', gain_inf), ('G_second_at_worst', curvature))},
            'equality_reduced_q_squared_coefficient': equal_beta}


def delay_linearization(model):
    dde = model['dde']
    wp = (Cp-4)/16
    eq = {w: wp, x: x_star, xd: x_star, y: 0, z: 1}
    same('DDE equilibrium for all gains and costs', dde.subs(eq), sp.zeros(4, 1))
    current = dde.jacobian((w, x, y, z)).subs(eq).applyfunc(sp.factor)
    delayed = sp.zeros(4, 4)
    delayed[:, 1] = dde.diff(xd).subs(eq)
    delayed = delayed.applyfunc(sp.factor)
    A, B = current[:2, :2], delayed[:2, :2]
    lam, E = sp.symbols('lambda E')
    delay_characteristic = sp.factor((lam*sp.eye(2)-A-B*E).det())
    a, b, c = R(4, 25)*wp, R(64, 125)*wp*(1-wp), R(384, 5)*wp*(1-wp)
    same('DDE exact cost-dependent characteristic', delay_characteristic, lam**2+c+k*(a*lam+b)*E)
    ly, lz = (Cp-60)/40, (172-15*Cp)/20
    same('DDE creator and auditor modes factor from full characteristic',
         (lam*sp.eye(4)-current-delayed*E).det(method='domain-ge'), (lam-ly)*(lam-lz)*delay_characteristic)
    return A, B, (a, b, c), (ly, lz)


def hopf_point(label, a, b, c):
    """a and b include gain. Verify the first imaginary crossing exactly."""
    d = sp.Symbol('delta', real=True)
    modulus = d**2-a*a*d-(a*a*c+b*b)
    gap = sp.sqrt(a**4+4*(a*a*c+b*b))
    d_plus, d_minus = (a*a+gap)/2, (a*a-gap)/2
    same(label+' both exact modulus roots', sp.Matrix([modulus.subs(d, d_plus), modulus.subs(d, d_minus)]),
         sp.zeros(2, 1))
    check(label+' Hurwitz at zero delay and both frequencies positive',
          a > 0 and b > 0 and c > b and d_minus < 0 < d_plus and c+d_minus > 0)
    same(label+' high-root crossing numerator', sp.diff(modulus, d).subs(d, d_plus), gap)
    omega = sp.sqrt(c+d_plus)
    tau = sp.atan(a*omega/b)/omega
    phase = (b-sp.I*a*omega)/d_plus
    same(label+' exact characteristic evaluated via phase', -omega**2+c+(sp.I*a*omega+b)*phase)
    same(label+' exact phase has unit modulus', phase*sp.conjugate(phase), 1)
    same(label+' exact reciprocal transversality identity',
         2/d_plus-a*a/(b*b+a*a*omega**2), gap/d_plus**2)
    check(label+' high root is simple with positive crossing', gap.is_positive and d_plus.is_positive)
    return {'a_with_gain': a, 'b_with_gain': b, 'c': c, 'delta_plus': d_plus, 'delta_minus': d_minus,
            'omega_c': omega, 'tau_c': tau, 'critical_phase': phase,
            'real_inverse_crossing_speed': gap/d_plus**2}


def number(ctx, value):
    """Convert an exact rational without a binary-float intermediate."""
    value = R(value)
    return ctx.mpf(int(value.p))/int(value.q)


def evaluate_point(ctx, point):
    a, b, c = (number(ctx, point[key]) for key in ('a_with_gain', 'b_with_gain', 'c'))
    delta = (a*a+ctx.sqrt(a**4+4*(a*a*c+b*b)))/2
    omega = ctx.sqrt(c+delta)
    tau = ctx.atan2(a*omega, b)/omega
    phase = (b-ctx.j*a*omega)/delta
    lam = ctx.j*omega
    D_lam = 2*lam+(a-tau*(a*lam+b))*phase
    speed = lam*(a*lam+b)*phase/D_lam
    return omega, tau, phase, speed


def dde_hopf(model, lin):
    A, B, coeff, transverse = lin
    benchmark = {Cp: 12, k: 20}
    a, b, c = (entry.subs(benchmark) for entry in coeff)
    point = hopf_point('4 benchmark', 20*a, 20*b, c)
    same('4 benchmark transverse modes stable', sp.Matrix(transverse).subs(benchmark),
         sp.Matrix([-R(6, 5), -R(2, 5)]))
    u, v, vd = sp.symbols('u v v_tau')
    variables = (u, v, vd)
    U = sp.Matrix(variables)
    field = model['dde'][:2, :].subs({y: 0, z: 1, **benchmark,
                                    w: R(1, 2)+u, x: x_star+v, xd: x_star+vd})
    polys = [sp.Poly(entry, *variables) for entry in field]
    homogeneous = {degree: sp.Matrix([
        sum(coef*sp.prod(arg**power for arg, power in zip(variables, powers))
            for powers, coef in poly.terms() if sum(powers) == degree)
        for poly in polys]) for degree in range(5)}
    same('4 no equilibrium constant term', homogeneous[0], sp.zeros(2, 1))
    same('4 all linear DDE coefficients', homogeneous[1],
         sp.Matrix([-R(15, 2)*v-vd, R(64, 25)*u-R(8, 5)*vd]))
    same('4 all quadratic DDE coefficients', homogeneous[2],
         sp.Matrix([5*v*vd, -R(16, 5)*u*vd-R(48, 5)*u*v+6*v*vd]))
    same('4 all cubic DDE coefficients', homogeneous[3],
         sp.Matrix([30*u*u*v+4*u*u*vd, 12*u*v*vd-16*u*v*v+10*v*v*vd]))
    same('4 exact quartic remainder', homogeneous[4], sp.Matrix([-20*u*u*v*vd, 20*u*v*v*vd]))
    A, B = (matrix.subs(benchmark) for matrix in (A, B))
    same('4 expansion and linearization agree', homogeneous[1], A*U[:2, :]+B*sp.Matrix([0, vd]))

    # N2(X)=H(X,X)/2 and N3(X)=T(X,X,X)/6, with H and T polarized below.
    X = tuple(sp.symbols('X_w X_x X_d'))
    Y = tuple(sp.symbols('Y_w Y_x Y_d'))
    H = homogeneous[2].jacobian(variables).subs(dict(zip(variables, X)))*sp.Matrix(Y)
    T_half = homogeneous[3].jacobian(variables).subs(dict(zip(variables, X)))*sp.Matrix(Y)
    same('4 H polarization recovers quadratic polynomial', H.subs(dict(zip(Y, X))).subs(dict(zip(X, variables))),
         2*homogeneous[2])
    same('4 T polarization recovers cubic polynomial', T_half.subs(dict(zip(Y, X))).subs(dict(zip(X, variables))),
         3*homogeneous[3])
    eval_T_half = sp.lambdify((*X, *Y), list(T_half), modules='math')
    # Avoid float constants in generated code by clearing denominators before evaluation.
    H_scale = sp.ilcm(*(coef.q for entry in H for coef in sp.Poly(entry, *X, *Y).coeffs()))
    eval_H = sp.lambdify((*X, *Y), list((H_scale*H).applyfunc(sp.expand)), modules='math')
    eval_N2 = sp.lambdify(variables, list((H_scale*homogeneous[2]).applyfunc(sp.expand)), modules='math')
    eval_N3 = sp.lambdify(variables, list(homogeneous[3]), modules='math')

    def harmonics(ctx):
        omega, tau, E, speed = evaluate_point(ctx, point)
        j = ctx.j
        g, h, m = (-number(ctx, A[0, 1]), -number(ctx, B[1, 1]), number(ctx, A[1, 0]))

        def operator(n):
            ell = j*n*omega
            return ((ell, g+E**n), (-m, ell+h*E**n))

        def lift(vec, n):
            return (*vec, E**n*vec[1])

        def solve(n, rhs):
            ((l11, l12), (l21, l22)) = operator(n)
            determinant = l11*l22-l12*l21
            return ((l22*rhs[0]-l12*rhs[1])/determinant, (l11*rhs[1]-l21*rhs[0])/determinant)

        def bilinear(first, second):
            return tuple(value/int(H_scale) for value in eval_H(*first, *second))

        right = (-(g+E)/(j*omega), ctx.mpc(1))
        left = (-m, -j*omega)
        P = lift(right, 1)
        conjugate = tuple(ctx.mpc(value.real, -value.imag) for value in P)
        rhs0 = bilinear(P, conjugate)
        rhs2 = tuple(value/2 for value in bilinear(P, P))
        c0, c2 = solve(0, rhs0), solve(2, rhs2)
        F = tuple(sum(entries) for entries in zip(bilinear(P, lift(c0, 0)),
                  bilinear(conjugate, lift(c2, 2)), eval_T_half(*P, *conjugate)))
        Bq = (-right[1], -h*right[1])
        column_tau = tuple(j*omega*E*value for value in Bq)
        column_omega = tuple(j*(value+tau*E*delayed) for value, delayed in zip(right, Bq))
        ct, co, forcing = (sum(p*entry for p, entry in zip(left, vec))
                           for vec in (column_tau, column_omega, F))
        system_det = ct.real*co.imag-co.real*ct.imag
        tau2 = (forcing.real*co.imag-co.real*forcing.imag)/system_det
        omega2 = (ct.real*forcing.imag-forcing.real*ct.imag)/system_det
        R3 = tuple(f-tau2*cti-omega2*coi for f, cti, coi in zip(F, column_tau, column_omega))
        return {'omega_c': omega, 'tau_c': tau, 'phase': E, 'dlambda_dtau': speed, 'q': right, 'p_T': left,
                'c0': c0, 'c2': c2, 'F3': F, 'R3': R3, 'tau2': tau2, 'omega2': omega2, 'l': -tau2*speed.real,
                'tau2_amplitude': tau2/4, 'l_amplitude': -tau2*speed.real/4, 'system_determinant': system_det,
                'rhs0': rhs0, 'rhs2': rhs2, 'q_lifted': P, 'c0_lifted': lift(c0, 0), 'c2_lifted': lift(c2, 2),
                'operator_0': operator(0), 'operator_1': operator(1), 'operator_2': operator(2),
                'projected_tau_column': ct, 'projected_omega_column': co}

    data = harmonics(mp.mp)
    interval = harmonics(mp.iv)
    check('4 interval arithmetic certifies Hopf direction and negative radial coefficient',
          interval['tau2'].a > 0 and interval['l'].b < 0 and interval['dlambda_dtau'].real.a > 0
          and interval['system_determinant'].a*interval['system_determinant'].b > 0)
    numerical_tol = mp.mpf('1e-65')
    right, left = mp.matrix(data['q']), mp.matrix([data['p_T']])
    L0, L1, L2 = (mp.matrix(data[f'operator_{n}']) for n in range(3))
    errors = {'right_eigenvector': mp.norm(L1*right), 'left_eigenvector': mp.norm(left*L1),
              'DC': mp.norm(L0*mp.matrix(data['c0'])-mp.matrix(data['rhs0'])),
              'second_harmonic': mp.norm(L2*mp.matrix(data['c2'])-mp.matrix(data['rhs2'])),
              'Fredholm': abs((left*mp.matrix(data['R3']))[0])}
    # Extract the cubic forcing independently from eight evenly spaced Fourier samples.
    forcing = mp.matrix([0, 0])
    P, dc, second = (data[key] for key in ('q_lifted', 'c0_lifted', 'c2_lifted'))
    for sample in range(8):
        eta = mp.expjpi(mp.mpf(sample)/4)
        first_order = tuple(2*mp.re(value*eta) for value in P)
        second_order = tuple(base+2*mp.re(value*eta**2) for base, value in zip(dc, second))
        combined = tuple(a+b for a, b in zip(first_order, second_order))
        cross = (mp.matrix(eval_N2(*combined))-mp.matrix(eval_N2(*first_order))
                 -mp.matrix(eval_N2(*second_order)))/int(H_scale)
        forcing += (cross+mp.matrix(eval_N3(*first_order)))*mp.conj(eta)/8
    errors['independent_Fourier_forcing'] = mp.norm(forcing-mp.matrix(data['F3']))
    speed = data['dlambda_dtau']
    errors['projected_eigenvalue_derivative'] = abs(speed+mp.j*data['projected_tau_column']/data['projected_omega_column'])
    errors['characteristic'] = abs(characteristic_value(point, mp.j*data['omega_c'], data['tau_c']))
    check('4 all harmonic, characteristic and transversality residuals below 1e-65',
          max(errors.values()) < numerical_tol)
    references = {'omega_c': '5.29646883521158', 'crossing_speed': '5.004009929875201',
                  'tau2': '0.8789911156581889', 'omega2': '-56.57374160435224', 'l': '-4.398480271025658'}
    observed = {**data, 'crossing_speed': speed.real}
    reference_errors = {key: abs(observed[key]-mp.mpf(value)) for key, value in references.items()}
    check('4 all reference deviations below 1e-10', max(reference_errors.values()) < mp.mpf('1e-10'))

    omega = sp.Symbol('omega_c', positive=True)
    E = sp.Symbol('E')
    L = lambda n: sp.I*n*omega*sp.eye(2)-A-B*E**n
    symbolic_q = sp.Matrix([-L(1)[0, 1]/L(1)[0, 0], 1])
    symbolic_p = sp.Matrix([[L(1)[1, 0], -L(1)[0, 0]]])
    f_w, f_x = sp.symbols('f_w f_x')
    harmonic_rhs = sp.Matrix([f_w, f_x])
    c0_exact = L(0).inv()*harmonic_rhs
    c2_exact = (L(2).adjugate()*harmonic_rhs)/L(2).det()
    return {'exact_crossing': point, 'A_current': A, 'B_delayed': B, 'homogeneous_terms': homogeneous,
            'H_X_Y': H, 'half_T_X_X_Y': T_half, 'L_0': L(0), 'L_1': L(1), 'L_2': L(2),
            'q_exact': symbolic_q, 'p_T_exact': symbolic_p,
            'lift_exact': 'lift(v,n)=(v_w,v_x,E^n*v_x)^T; U=lift(q,1)',
            'c0_exact_in_f': c0_exact, 'c0_rhs': 'f=H(U,conjugate(U))',
            'c2_exact_in_f': c2_exact, 'c2_rhs': 'f=H(U,U)/2',
            'F3_exact': 'H(U,lift(c0,0))+H(conjugate(U),lift(c2,2))+T(U,U,conjugate(U))/2',
            'R3_exact': 'F3-tau2*(i*omega_c*B*E*q)-omega2*(i*(I+tau_c*B*E)*q)',
            'tau2_exact': 'Im(conj(s)*f)/Im(conj(s)*t)', 'omega2_exact': 'Im(conj(t)*f)/Im(conj(t)*s)',
            'projection_symbols': 'f=p_T*F3; t=p_T*(i*omega_c*B*E*q); s=p_T*(i*(I+tau_c*B*E)*q)',
            'crossing_derivative_exact': 'lambda*(a_with_gain*lambda+b_with_gain)*E / (2*lambda + (a_with_gain-tau_c*(a_with_gain*lambda+b_with_gain))*E)',
            'radial_normalization': 'r=abs(x_first_complex_Fourier_coefficient); real amplitude A=2*r',
            'amplitude_conversion_factor_tau2_l': R(1, 4), 'computed': data,
            'interval_tau2': str(interval['tau2']), 'interval_l': str(interval['l']),
            'residuals': errors, 'reference_values_v1_1': references, 'reference_absolute_errors': reference_errors}


def characteristic_value(point, lam, delay):
    a, b, c = (number(mp.mp, point[key]) for key in ('a_with_gain', 'b_with_gain', 'c'))
    return lam**2+c+(a*lam+b)*mp.exp(-lam*delay)


def stochastic(model):
    ui = sp.Symbol('u_i', real=True)
    delta = sp.Symbol('DeltaU_i', real=True)
    sigma, sz = sp.symbols('sigma sigma_z', positive=True)
    logit = sp.log(ui/(1-ui))
    mobility = ui*(1-ui)
    drift = sp.factor(logit.diff(ui)*mobility*delta+logit.diff(ui, 2)*(sigma*mobility)**2/2)
    diffusion = sp.factor(logit.diff(ui)*sigma*mobility)
    same('5 exact logit Ito drift', drift, delta+sigma**2*(ui-R(1, 2)))
    same('5 exact logit Ito diffusion', diffusion, sigma)
    logq = sp.log(q)
    dq_drift = -model['ode'][3].subs(z, 1-q)
    dq_diffusion = -sz*(1-q)*q
    log_drift = sp.factor(logq.diff(q)*dq_drift+logq.diff(q, 2)*dq_diffusion**2/2)
    log_diffusion = sp.factor(logq.diff(q)*dq_diffusion)
    boundary_drift = 5-12*w+3*(1-x)-sz**2/2
    same('5 log deficit drift on transverse linearization', log_drift.subs({y: 0, q: 0}), boundary_drift)
    remainder = (q*(12*w-5-3*(1-x)+sz**2)-sz**2*q*q/2-6*y*(1-x)*(1-q))
    same('5 exact drift remainder is O(y,q)', log_drift-boundary_drift, remainder)
    same('5 exact log deficit diffusion and O(q) correction', log_diffusion, -sz*(1-q))
    equilibrium = {w: R(1, 2), x: x_star, y: 0, z: 1}
    eq_diffusion = sp.Matrix([sigma*s*(1-s) for s in (w, x, y, z)]).subs(equilibrium)
    same('5 equilibrium diffusion vector', eq_diffusion, sp.Matrix([sigma/4, 4*sigma/25, 0, 0]))
    check('5 both interior diffusion coefficients strictly positive',
          eq_diffusion[0].is_positive and eq_diffusion[1].is_positive)
    same('5 frozen benchmark transverse exponent', boundary_drift.subs(equilibrium), -R(2, 5)-sz**2/2)
    return {'logit_drift': drift, 'logit_diffusion': diffusion, 'q_drift': dq_drift,
            'q_diffusion': dq_diffusion, 'log_q_drift_exact': log_drift, 'log_q_diffusion_exact': log_diffusion,
            'log_q_drift_boundary_linearization': boundary_drift, 'log_q_drift_remainder': remainder,
            'log_q_diffusion_remainder': sz*q, 'isotropic_diffusion_at_E_star': eq_diffusion,
            'frozen_E_star_as_exponent': boundary_drift.subs(equilibrium),
            'face_path_transverse_exponent': 'lim_{t->infinity} (1/t)*integral_0^t [5-12*w(s)+3*(1-x(s))] ds - sigma_z^2/2, if the limit exists'}


def intersection(lin):
    _, _, coeff, transverse = lin
    at = {Cp: cost_crit, k: 20}
    wp = ((Cp-4)/16).subs(at)
    a, b, c = (entry.subs(at) for entry in coeff)
    ly, lz = (entry.subs(at) for entry in transverse)
    check('6 exact intersection target and transverse modes', wp == w_crit and ly == -R(91, 75) and lz == 0)
    check('6 exact intersection quasi-polynomial coefficients', (a, b, c) == (R(28, 375), R(3584, 28125), R(7168, 375)))
    exact = hopf_point('6 intersection', 20*a, 20*b, c)
    omega, tau, phase, derivative = evaluate_point(mp.mp, exact)
    residuals = [abs(characteristic_value(exact, sign*mp.j*omega, tau)) for sign in (1, -1)]
    check('6 simultaneous simple imaginary pair with residual below 1e-14',
          max(residuals) < mp.mpf('1e-14') and derivative.real > 0)
    auditor_cost_slope = number(mp.mp, transverse[1].diff(Cp))
    check('6 zero root simple and stability boundaries transverse',
          ly != 0 and exact['c']+exact['b_with_gain'] > 0 and auditor_cost_slope*derivative.real < 0)
    omega_exact, tau_exact = (mp.mpf(str(sp.N(exact[key], 75))) for key in ('omega_c', 'tau_c'))
    check('6 SymPy and mpmath evaluations agree below 1e-70',
          max(abs(omega_exact-omega), abs(tau_exact-tau)) < mp.mpf('1e-70'))
    return {'C_p': cost_crit, 'k_p': 20, 'w_star': wp, 'a_gain_free': a, 'b_gain_free': b, 'c': c,
            'lambda_y': ly, 'lambda_z': lz, 'exact_crossing': exact, 'omega_c': omega, 'tau_c': tau,
            'd_lambda_d_tau': derivative, 'lambda_plus': mp.j*omega, 'lambda_minus': -mp.j*omega,
            'phase': phase, 'quasipolynomial_residuals': residuals,
            'boundary_jacobian_determinant_in_Cp_tau': auditor_cost_slope*derivative.real}


def exact_json(value):
    if isinstance(value, sp.MatrixBase):
        return value.tolist()
    if isinstance(value, sp.Basic):
        return str(value)
    if isinstance(value, mp.mpc):
        return {'real': mp.nstr(value.real, 50), 'imag': mp.nstr(value.imag, 50)}
    if isinstance(value, mp.mpf):
        return mp.nstr(value, 50)
    raise TypeError(f'Unsupported JSON value: {type(value)}')


def main():
    mp.mp.dps = 80
    mp.iv.dps = 60
    model = read_model()
    blocks = {1: global_stability(model), 2: transcritical(model), 3: remedy(model)}
    lin = delay_linearization(model)
    blocks[4] = dde_hopf(model, lin)
    blocks[5] = stochastic(model)
    blocks[6] = intersection(lin)
    result = {'source': {'path': 'SPEC.md', **model}, 'software': {'sympy': sp.__version__, 'mpmath': mp.__version__},
              'precision': {'mpmath_dps': mp.mp.dps,
              'interval_dps': mp.iv.dps, 'reported_significant_digits': 50}, 'blocks': blocks,
              'assertions': CHECKS, 'assertions_passed': len(CHECKS), 'all_passed': True}
    (HERE/'theory_v12_verified.json').write_text(json.dumps(result, default=exact_json, indent=2)+'\n', encoding='utf-8')
    print(f'{len(CHECKS)} assertions passed across {len(blocks)} verification blocks')
    for key in ('omega_c', 'tau_c', 'tau2', 'omega2', 'l'):
        print(f'benchmark {key} = {mp.nstr(blocks[4]["computed"][key], 28)}')
    for key in ('omega_c', 'tau_c'):
        print(f'intersection {key} = {mp.nstr(blocks[6][key], 28)}')


if __name__ == '__main__':
    main()
