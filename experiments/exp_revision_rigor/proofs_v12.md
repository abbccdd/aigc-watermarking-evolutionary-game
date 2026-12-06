# Mathematical proofs for the v1.2 revision

The notation follows the benchmark in \(\texttt{SPEC.md}\). The ordinary differential equations are used unless a delay or diffusion is specified. The accompanying verification record gives the exact algebra, multiprecision values, and residuals.

## 1. Theorem 2B — Global asymptotic stability on the invariant face

Set \(C_p=12\). For every \(0<k_p\leq 80\), the equilibrium \(E^*=(1/2,4/5,0,1)\) is globally asymptotically stable relative to \(\operatorname{relint}\mathcal M\), where \(\mathcal M=\{(w,x,0,1):0\leq w,x\leq 1\}\).

**Proof.** The factors \(y(1-y)\) and \(z(1-z)\) establish invariance of \(\mathcal M\). On its relative interior the equations are

\[
\begin{aligned}
\dot w&=w(1-w)A(x), & A(x)&=(4/5-x)\bigl(30+k_p(1-x)\bigr),\\
\dot x&=x(1-x)\bigl[wF_p(x)-8\bigr], & F_p(x)&=16+k_p(4/5-x).
\end{aligned}
\]

The affine fine is nonnegative on \([0,1]\) precisely when both endpoint values \(16+4k_p/5\) and \(16-k_p/5\) are nonnegative. On the model's gain domain \(k_p\geq 0\), this is equivalent to \(k_p\leq80\). Over all real slopes the corresponding interval is \([-20,80]\). For \(0<k_p\leq80\) and \(0<x<1\), the identity \(F_p(x)=16-k_p/5+k_p(1-x)\) gives \(F_p(x)>0\).

Define \(V(w,x)=V_w(w)+V_x(x)\), where

\[
\begin{aligned}
V_w(w)&=\int_{1/2}^{w}\frac{s-1/2}{s(1-s)}\,ds
       =-\tfrac12\ln\bigl(4w(1-w)\bigr),\\
V_x(x)&=-\int_{4/5}^{x}\frac{A(s)}{F_p(s)s(1-s)}\,ds,\\
V_w'(w)&=\frac{w-1/2}{w(1-w)},\qquad
V_x'(x)=\frac{(x-4/5)(30+k_p(1-x))}{F_p(x)x(1-x)}.
\end{aligned}
\]

Both terms vanish at their respective reference values. The identity \(4w(1-w)=1-(2w-1)^2\) gives \(V_w(w)>0\) for \(w\ne1/2\), and the logarithm diverges to \(+\infty\) at either end. The sign of \(V_x'(x)\) is the sign of \(x-4/5\). Integrating with the indicated orientation gives \(V_x(x)>0\) for \(x\ne4/5\).

For fixed \(k_p\in(0,80]\), removing the pole at \(x=0\) leaves a bounded remainder, so

\[
V_x'(x)=-\frac{k_p+30}{k_p+20}\frac{1}{x}+O(1),\qquad
V_x(x)=\frac{k_p+30}{k_p+20}\ln\frac{1}{x}+O(1)
\quad (x\downarrow0).
\]

At the other endpoint write \(d=1-x\). If \(0<k_p<80\), then

\[
V_x'(x)=\frac{30}{80-k_p}\frac{1}{d}+O(1),\qquad
V_x(x)=\frac{30}{80-k_p}\ln\frac{1}{d}+O(1)
\quad (d\downarrow0).
\]

At \(k_p=80\), the factor \(F_p(x)=80d\) gives a double pole in the derivative:

\[
V_x'(x)=\frac{3}{40d^2}-\frac{1}{10d}+O(1),\qquad
V_x(x)=\frac{3}{40d}+\frac{1}{10}\ln d+O(1)
\quad (d\downarrow0).
\]

In both upper-end cases \(V_x\to+\infty\). Since each summand is nonnegative and diverges at its own endpoints, every finite sublevel of \(V\) lies in a closed rectangle strictly inside \((0,1)^2\) and is compact by continuity.

Along a trajectory,

\[
\begin{aligned}
\dot V
  &=(w-\tfrac12)A(x)-\frac{A(x)}{F_p(x)}\bigl[wF_p(x)-8\bigr]\\
  &=A(x)\left(\frac{8}{F_p(x)}-\tfrac12\right)
  =-\frac{k_p\bigl(30+k_p(1-x)\bigr)(x-4/5)^2}{2F_p(x)}\leq0 .
\end{aligned}
\]

The compact sublevel through any interior initial condition is positively invariant and provides forward continuation. There \(\dot V=0\) exactly at \(x=4/5\). On this line \(\dot w=0\) and \(\dot x=(64/25)(w-1/2)\), so its only invariant subset is \(\{(1/2,4/5)\}\). LaSalle's invariance principle gives convergence to that point. Lyapunov stability follows by taking a sufficiently small sublevel inside any given neighborhood, using strict positivity on the boundary of a small ball around the equilibrium. \(\square\)

## 2. Theorem 4 — General-gain transcritical bifurcation

At zero delay, fix \(k_p>0\) and impose \(y=0\). Set

\[
q=1-z,\qquad \mu=C_p-\frac{172}{15},\qquad
d_w=w-\frac{7}{15},\qquad d_x=x-\frac45.
\]

The boundary branch is \(q=0\), \(d_x=0\), \(d_w=\mu/16\). At the critical point, the \((w,x)\) linear block and its \(q\) column are

\[
J_{wx}=
\begin{pmatrix}
0&-\dfrac{56(k_p+150)}{1125}\\[2pt]
\dfrac{64}{25}&-\dfrac{28k_p}{375}
\end{pmatrix},
\qquad
b_q=\begin{pmatrix}224/75\\-4/25\end{pmatrix}.
\]

Its trace is \(-28k_p/375<0\) and its determinant is \(3584(k_p+150)/28125>0\). Thus it is Hurwitz for every \(k_p>0\). At \(k_p=0\) its eigenvalues are \(\pm (32\sqrt{105}/75)i\), giving two additional center directions. The creator eigenvalue at the critical point is \(-91/75\).

At \(\mu=0\) the center direction is one-dimensional. With the parameter adjoined through \(\dot\mu=0\), a center manifold has coordinates \((q,\mu)\) and can be chosen through the boundary equilibrium branch. Its \(q\) tangent satisfies

\[
J_{wx}\begin{pmatrix}h_w\\h_x\end{pmatrix}+b_q=0,\qquad
h_w=\frac{29k_p+150}{16(k_p+150)},\qquad h_x=\frac{60}{k_p+150}.
\]

The first row determines \(h_x\), and the second gives \(16h_w=1+(7/15)k_p h_x\). Consequently,

\[
d_w=\frac{\mu}{16}+h_wq+O(q^2+|\mu q|),\qquad
d_x=h_xq+O(q^2+|\mu q|).
\]

The exact auditor equation is \(\dot q=q(1-q)(-12d_w-3d_x)\). Substitution gives

\[
\begin{aligned}
\dot q&=-\frac34\mu q+\beta(k_p)q^2+
       O\bigl(|q|^3+|\mu|q^2+\mu^2|q|\bigr),\\
\beta(k_p)&=-12h_w-3h_x=-\frac{3(29k_p+390)}{4(k_p+150)}<0 .
\end{aligned}
\]

The reduced vector field has the exact factor \(q\). Applying the implicit function theorem to the other factor gives the crossing branch

\[
\left.\frac{dC_p}{dq}\right|_{q=0}
=\frac43\beta(k_p)=-\frac{29k_p+390}{k_p+150}.
\]

For \(\mu<0\) this branch has \(q>0\), and its center eigenvalue is \(q(\beta+o(1))<0\). The boundary branch has center eigenvalue \(-3\mu/4\). The complementary eigenvalues stay stable locally by continuity. These signs establish the transcritical exchange, with the mixed branch in the feasible region on the low-cost side. At \(k_p=20\),

\[
(h_w,h_x)=\left(\frac{73}{272},\frac6{17}\right),\qquad
\beta=-\frac{291}{68},\qquad \left.\frac{dC_p}{dq}\right|_0=-\frac{97}{17}.
\]

## 3. Corollary 1 — Exact surcharge threshold and one-sided remedy

At \(x^*=4/5\), \(y^*=0\), and \(z^*=1\), the regulator coordinate is \(w^*=(C_p-4)/16\). Below, write \(w=w^*\), so \(C_p\in[48/5,72/5]\) corresponds to \(w\in[7/20,13/20]\). Replacing \(F_a\) in the payoffs preserves this equilibrium branch since the regulator's \(F_a\) term is multiplied by \(1-z\). The creator eigenvalue is \(-7/5+2w/5<0\), and the \((w,x)\) block has trace \(-4k_pw/25<0\) and determinant \((64/25)w(1-w)(30+k_p/5)>0\) for \(k_p>0\). The remaining strict linear stability condition is \(\lambda_z<0\).

With the linear surcharge \(\gamma_a(1/2-w)\), the auditor eigenvalue is

\[
\lambda_z=\frac{28}{5}-12w-\gamma_aw(1/2-w).
\]

At \(w=7/20\), strict negativity requires \(\gamma_a>80/3\). At \(w=13/20\), it requires \(\gamma_a<880/39\). The difference \(80/3-880/39=160/39>0\) proves infeasibility.

With the quadratic surcharge the eigenvalue is

\[
\lambda_z=\frac{28}{5}-12w-\gamma_aw(1/2-w)^2.
\]

The baseline eigenvalue is strictly negative for \(w\in(7/15,13/20]\), and a nonnegative surcharge preserves this sign. At \(w=7/15\), \(\lambda_z=-\gamma_a(7/15)(1/30)^2<0\) whenever \(\gamma_a>0\). For \(w\in[7/20,7/15)\), division by the positive \(w(1/2-w)^2\) gives \(\lambda_z<0\) if and only if \(\gamma_a>G(w)\), with

\[
G(w)=\frac{28/5-12w}{w(1/2-w)^2},\qquad
G'(w)=\frac{16(60w^2-42w+7)}{5w^2(2w-1)^3}.
\]

The two derivative roots are \(7/20\pm\sqrt{21}/60\). The minus root is below the interval, and \(3\sqrt{21}<21\) places the plus root below \(7/15\). Hence the unique interior critical point and corresponding cost are

\[
w_{\rm worst}=\frac7{20}+\frac{\sqrt{21}}{60},\qquad
C_{p,{\rm worst}}=\frac{48}{5}+\frac{4\sqrt{21}}{15}.
\]

At this root the derivative of the numerator factor \(60w^2-42w+7\) is \(2\sqrt{21}>0\), while the denominator of \(G'\) is negative. Thus \(G''(w_{\rm worst})<0\). Direct evaluation gives \(G(7/20)=1600/9\), \(\lim_{w\uparrow7/15}G(w)=0\), and

\[
G(w_{\rm worst})=\gamma_a^{\inf}=\frac{936+24\sqrt{21}}{5}>\frac{1600}{9}.
\]

The maximum is attained, so \(\gamma_a>\gamma_a^{\inf}\) is necessary and sufficient for strict linear stability throughout the closed cost interval. At equality, \(w_{\rm worst}\) is the unique point with a zero auditor eigenvalue. There \(\lambda_z'(w_{\rm worst})=0\) because \(\lambda_z=w(1/2-w)^2(G(w)-\gamma_a)\) and \(G'(w_{\rm worst})=0\). On \(y=0\), the center tangent of \(x\) with respect to \(q=1-z\) is

\[
h_x=\frac{12+\gamma_a(1/2-w_{\rm worst})^2}{30+k_p/5}>0 .
\]

Indeed, the regulator row at \(\lambda_z=0\) balances its \(x\) derivative against its \(q\) forcing. In the equation for \(\dot q\), the \(w\) derivative of the growth rate vanishes at the maximizer, while its \(x\) derivative is \(-3\). Thus \(\dot q=-3h_xq^2+O(q^3)\), giving one-sided nonlinear attraction for feasible \(q\geq0\) on the center manifold at equality.

For the one-sided fine, the two pieces are

\[
F_a^{\rm one}(w)=10+\gamma_a\max(0,1/2-w)^2
=\begin{cases}
10+\gamma_a(1/2-w)^2,&w\leq1/2,\\
10,&w>1/2.
\end{cases}
\]

The values at the joining point coincide and the one-sided derivatives both vanish there. This fine is \(C^1\) and equals the full quadratic fine for all \(w\leq1/2\). For \(w>1/2\), the baseline eigenvalue is at most \(-2/5\), so the same strict threshold applies throughout the interval.

## 4. Theorem 5 — Third-order delay Hopf calculation

Here \(C_p=12\) and \(k_p=20\). On \(\mathcal M\) put \(u=w-1/2\), \(v=x-4/5\), and \(v_\tau=v(t-\tau)\). Only the argument of the fine is delayed. The exact shifted equations are

\[
\dot u=(1/4-u^2)(-30v-4v_\tau+20vv_\tau),\qquad
\dot v=(4/25-3v/5-v^2)(16u-10v_\tau-20uv_\tau).
\]

Their expansion through degree three in \((u,v,v_\tau)\) is

\[
\begin{aligned}
\dot u={}&-\frac{15}{2}v-v_\tau
      +5vv_\tau+30u^2v+4u^2v_\tau+O_4,\\
\dot v={}&\frac{64}{25}u-\frac85 v_\tau
      -\frac{16}{5}uv_\tau-\frac{48}{5}uv+6vv_\tau
      +12uvv_\tau-16uv^2+10v^2v_\tau+O_4 .
\end{aligned}
\]

Every omitted degree-one through degree-three monomial has coefficient zero. The exact degree-four terms are \(-20u^2vv_\tau\) and \(20uv^2v_\tau\), respectively.

### A. Critical linear mode and crossing

Write \(L(\lambda;\tau)=\lambda I-A-Be^{-\lambda\tau}\), with

\[
A=\begin{pmatrix}0&-15/2\\64/25&0\end{pmatrix},\qquad
B=\begin{pmatrix}0&-1\\0&-8/5\end{pmatrix}.
\]

A useful form for the determinant is \(D(\lambda;\tau)=\lambda^2+c+(\alpha\lambda+\eta)e^{-\lambda\tau}\). Here \((\alpha,\eta,c)=(8/5,64/25,96/5)\). At \(\lambda=i\omega\), set \(\delta=\omega^2-c\). The modulus relation is

\[
\delta^2-\alpha^2\delta-(\alpha^2c+\eta^2)=0,\qquad
\delta_\pm=\frac{\alpha^2\pm\sqrt{\alpha^4+4(\alpha^2c+\eta^2)}}2 .
\]

In both this calculation and the intersection below, \(c>\eta>0\) and \(\alpha>0\). The modulus polynomial at \(\delta=-c\) is \(c^2-\eta^2>0\), and its value at \(0\) is negative. Thus \(-c<\delta_-<0<\delta_+\) and both frequencies \(\omega_\pm=\sqrt{c+\delta_\pm}\) are positive. The first phases \(\omega_\pm\tau_\pm\) are \(\arctan(\alpha\omega_+/\eta)\) and \(\pi+\arctan(\alpha\omega_-/\eta)\), respectively, from \((\eta+i\alpha\omega)e^{-i\omega\tau}=\delta\). Since \(\omega_+>\omega_-\), the positive-\(\delta\) root crosses first. At zero delay the polynomial is Hurwitz, and \(D(0;\tau)=c+\eta>0\). Any root with \(\operatorname{Re}\lambda\geq0\) satisfies \(|\lambda|^2\leq c+\alpha|\lambda|+\eta\). This uniform bound and continuity of the characteristic equation imply that before the first imaginary pair there is no root in the closed right half-plane. All other roots have negative real part at the first crossing.

For the benchmark this gives

\[
\omega_c=\frac{\sqrt{512+32\sqrt{35}}}{5},\qquad
\tau_c=\frac{\arctan(5\omega_c/8)}{\omega_c},\qquad
E=e^{-i\omega_c\tau_c}=\frac{\eta-i\alpha\omega_c}{\delta_+}.
\]

Implicit differentiation gives

\[
\lambda_\tau=\frac{\lambda(\alpha\lambda+\eta)e^{-\lambda\tau}}
 {2\lambda+\bigl[\alpha-\tau(\alpha\lambda+\eta)\bigr]e^{-\lambda\tau}},
\qquad
\operatorname{Re}\frac1{\lambda_\tau}
=\frac{2\delta_+-\alpha^2}{\delta_+^2}>0
\quad\text{at }(\lambda,\tau)=(i\omega_c,\tau_c).
\]

For the second identity, divide \(D_\lambda\) by \(\lambda(\alpha\lambda+\eta)E\), use \((\alpha\lambda+\eta)E=\delta_+\), and take real parts using \(\eta^2+\alpha^2\omega_c^2=\delta_+^2\). The positive reciprocal real part gives a simple root and positive crossing speed. Normalized right and left nullvectors of \(L(i\omega_c;\tau_c)\) may be chosen as

\[
q=\begin{pmatrix}-(15/2+E)/(i\omega_c)\\1\end{pmatrix},
\qquad
p^\top=\begin{pmatrix}-64/25&-i\omega_c\end{pmatrix}.
\]

The left vector is a row acting by ordinary matrix multiplication. This row needs only to span the left kernel for the solvability condition. The leading complex first Fourier coefficient of \(x-x^*\) is normalized to \(c_1=q_x=1\) in the order-one mode. For the physical oscillation with first coefficient \(r\geq0\), the real first-harmonic amplitude is \(A_{\rm cos}=2r\). For example, \(q_w\approx0.180738227319839+1.470636646047703i\). The frequency, delay, and crossing derivative are

\[
\omega_c\approx5.296468835211580,\qquad
\tau_c\approx0.241184272482579,\qquad
\lambda_\tau\approx5.004009929875201-0.923573449016316i.
\]

### B. Second-order harmonics and cubic solvability

Let \(N_2,N_3\) be the displayed homogeneous quadratic and cubic terms. Use the symmetric forms \(H=D^2N_2(0)\), \(T=D^3N_3(0)\), so that \(N_2(X)=H(X,X)/2\) and \(N_3(X)=T(X,X,X)/6\). Equivalently,

\[
H(X,Y)=DN_2(X)Y,\qquad \tfrac12T(X,X,Y)=DN_3(X)Y .
\]

Set \(L_n=L(in\omega_c;\tau_c)\) and \(P_n(a)=(a_w,a_x,E^n a_x)^\top\), and put \(U=P_1(q)\). With \(\theta=\Omega t\) and the time origin chosen to make the first \(x\) coefficient real, write the state perturbation as

\[
r(q e^{i\theta}+\overline q e^{-i\theta})
+r^2(c_0+c_2 e^{2i\theta}+\overline{c}_2e^{-2i\theta})+O(r^3).
\]

The \(r^2\) equations are \(L_0c_0=H(U,\overline U)\) and \(L_2c_2=H(U,U)/2\). For an explicit solution, let \(f_0=H(U,\overline U)\), \(f_2=H(U,U)/2\), and \(\ell_2=2i\omega_c\). Then

\[
\begin{aligned}
c_{0,x}&=\tfrac{2}{17} f_{0,w},\qquad
c_{0,w}=\tfrac{25}{64}\bigl(\tfrac85 c_{0,x}-f_{0,x}\bigr),\\
c_2&=\frac{1}{\ell_2(\ell_2+\tfrac85E^2)+\tfrac{64}{25}(\tfrac{15}{2}+E^2)}
\begin{pmatrix}
\ell_2+\tfrac85E^2&-\tfrac{15}{2}-E^2\\
\tfrac{64}{25}&\ell_2
\end{pmatrix}f_2 .
\end{aligned}
\]

The first-crossing spectrum gives invertibility of \(L_0,L_2\). Numerically the solutions are

\[
c_0\approx\begin{pmatrix}-3.176208553635403\\0.340213133778520\end{pmatrix},\qquad
c_2\approx\begin{pmatrix}
-1.301948745073749-1.578975258036201i\\
-2.387505645499084+1.152385511356875i
\end{pmatrix}.
\]

To third order, the quadratic interactions use the pairs of harmonic indices \((1,0)\) and \((-1,2)\). The cubic interaction uses the three permutations of \((1,1,-1)\). The resulting first-harmonic nonlinear forcing is

\[
F_3=H\bigl(U,P_0(c_0)\bigr)+H\bigl(\overline U,P_2(c_2)\bigr)
     +\tfrac12T(U,U,\overline U).
\]

In physical time let \(\tau=\tau_c+\tau_2r^2+o(r^2)\) and \(\Omega=\omega_c+\omega_2r^2+o(r^2)\). The parameter and frequency shifts enter the first-harmonic equation through the derivatives of \(L(i\Omega;\tau)\). Thus

\[
\begin{aligned}
L_1c_{3,1}&=R_3,\qquad
R_3=F_3-\tau_2(i\omega_cBE)q-\omega_2\,i(I+\tau_cBE)q,\\
f&=p^\top F_3,\qquad t=p^\top(i\omega_cBE)q,\qquad
s=p^\top i(I+\tau_cBE)q .
\end{aligned}
\]

Fredholm solvability, \(p^\top R_3=0\), gives the real linear system \(t\tau_2+s\omega_2=f\). Since \(s=i p^\top L_\lambda q\neq0\) at the simple root, \(\lambda_\tau=-i\,t/s\) shows that \(\operatorname{Im}(t/s)\neq0\) by transversality. The system is invertible and its solution is

\[
\tau_2=\frac{\operatorname{Im}(\overline s\,f)}{\operatorname{Im}(\overline s\,t)},\qquad
\omega_2=\frac{\operatorname{Im}(\overline t\,f)}{\operatorname{Im}(\overline t\,s)} .
\]

The projected solution yields

\[
\tau_2\approx0.878991115658190,\qquad \omega_2\approx-56.573741604352231 .
\]

The real cubic radial coefficient in physical time follows from the steady-amplitude condition for the local Hopf radial equation \(\dot r=\operatorname{Re}(\lambda_\tau)(\tau-\tau_c)r+l r^3+\text{higher-order terms}\). Its value is \(l=-\tau_2\operatorname{Re}(\lambda_\tau)\approx-4.398480271025663\). The verification encloses \(\tau_2\) in \((0.87899111565818,0.87899111565820)\) and \(l\) in \((-4.39848027102568,-4.39848027102564)\) by interval evaluation of the exact expressions. The positive crossing and negative cubic coefficient imply a supercritical Hopf bifurcation with a locally orbitally asymptotically stable periodic branch for \(\tau>\tau_c\). At \(C_p=12\), the transverse exponents of the equilibrium are \(-6/5\) and \(-2/5\). The corresponding transverse rates remain negative along the small cycles by continuity.

If the leading real cosine is normalized to unit amplitude, the expansion parameter becomes \(A_{\rm cos}=2r\). Hence \(\tau_2^{(A)}=\tau_2/4\approx0.219747778914547\) and \(l^{(A)}=l/4\approx-1.099620067756416\).

## 5. Itô logit transform and transverse stochastic exponent

For \(0<u_i<1\), put \(v_i=\ln(u_i/(1-u_i))\). Its derivatives are \(v_i'=1/[u_i(1-u_i)]\) and \(v_i''=(2u_i-1)/[u_i^2(1-u_i)^2]\). Thus for

\[
du_i=u_i(1-u_i)\Delta U_i(\mathbf u)\,dt+
      \sigma_i u_i(1-u_i)\,dW_i
\]

Itô's formula gives

\[
dv_i=\bigl[\Delta U_i(\mathbf u)+\sigma_i^2(u_i-\tfrac12)\bigr]dt+\sigma_i\,dW_i.
\]

For \(q=1-z>0\) the full model gives

\[
dq=q(1-q)\bigl[5-12w+3(1-x)-6y(1-x)\bigr]dt-\sigma_zq(1-q)dW_z.
\]

The exact log-deficit equation is

\[
d\ln q=
\left[(1-q)\bigl(5-12w+3(1-x)-6y(1-x)\bigr)-\tfrac12\sigma_z^2(1-q)^2\right]dt
-\sigma_z(1-q)dW_z .
\]

Its drift is \(5-12w+3(1-x)-\sigma_z^2/2+O(y,q)\) uniformly for \(w,x\in[0,1]\), and its diffusion coefficient is \(-\sigma_z+\sigma_z q\). Along the face process \((w(t),x(t),0,1)\) the linear transverse perturbation \(\widehat q(t)>0\) therefore satisfies

\[
d\ln\widehat q=\left[5-12w(t)+3(1-x(t))-\tfrac12\sigma_z^2\right]dt-\sigma_z\,dW_z.
\]

The almost-sure exponential growth rate, when the indicated time average exists, is

\[
\Lambda_z=\lim_{t\to\infty}\frac{1}{t}
\int_0^t\bigl[5-12w(s)+3(1-x(s))\bigr]\,ds-\frac{\sigma_z^2}{2}.
\]

This follows by integration and \(W_z(t)/t\to0\) almost surely. In the isotropic model, \(g_w(E^*)=\sigma/4>0\) and \(g_x(E^*)=4\sigma/25>0\) for \(\sigma>0\), so the deterministic \(E^*\) cannot be a constant stochastic solution. The value \(-2/5-\sigma_z^2/2\) is the exponent for the transverse equation with the face coordinates frozen at \(E^*\). For a genuinely noisy face the time average above determines the exponent.

## 6. Zero–Hopf spectrum at the dual-boundary intersection

For the delayed model with general cost and \(x^*=4/5\), the target branch has \(w^*=(C_p-4)/16\). Linearization in the order \((w,x,y,z)\) has an upper block triangular characteristic matrix. Its determinant is

\[
(\lambda-\lambda_y)(\lambda-\lambda_z)
\left[\lambda^2+c+k_p(a\lambda+b)e^{-\lambda\tau}\right],
\quad
\lambda_y=\frac{C_p-60}{40},\quad
\lambda_z=\frac{172-15C_p}{20},
\]

\[
a=\frac4{25}w^*,\qquad b=\frac{64}{125}w^*(1-w^*),\qquad
c=\frac{384}{5}w^*(1-w^*).
\]

At \((C_p,k_p)=(172/15,20)\), \(w^*=7/15\) and

\[
(a,b,c)=\left(\frac{28}{375},\frac{3584}{28125},\frac{7168}{375}\right),\qquad
(\alpha,\eta)=(k_pa,k_pb)=\left(\frac{112}{75},\frac{14336}{5625}\right).
\]

Applying the positive-\(\delta\) formula in Section 4 gives the exact first crossing

\[
\omega_c=\frac{\sqrt{113792+896\sqrt{1985}}}{75},\qquad
\tau_c=\frac{\arctan(75\omega_c/128)}{\omega_c}.
\]

Numerically, \(\omega_c\approx5.227479385497327\) and \(\tau_c\approx0.240120801537354\). Evaluation at the conjugate pair gives an absolute quasipolynomial residual of \(1.84\times 10^{-80}\) for each sign at 80-digit working precision. The exact identity \(e^{-i\omega_c\tau_c}=(\eta-i\alpha\omega_c)/(\omega_c^2-c)\), together with the modulus equation, also gives a zero residual symbolically.

At this delay the transverse eigenvalues are \(\lambda_y=-91/75<0\) and \(\lambda_z=0\). The roots \(\pm i\omega_c\) are simple by the crossing calculation, and the zero root is simple because \(D(0;\tau_c)=c+\eta>0\) and \(\lambda_y\ne0\). The remaining delay roots are stable by the first-crossing argument. At fixed \(k_p=20\), the two stability boundaries intersect transversely since \(\partial_{C_p}\lambda_z=-3/4\), \(\partial_\tau\lambda_z=0\), and \(\partial_\tau\operatorname{Re}\lambda_+\approx4.622223336040513>0\). These computations establish the linear zero–Hopf spectrum and crossing conditions.

### Method references for integration

The compact-sublevel argument uses LaSalle's invariance theorem. The delay proof uses the characteristic matrix and the local Hopf reduction for retarded equations. [IEEE RAS, *Nonlinear Control*, Theorem 4.4](https://www.ieee-ras.org/ras-university/?ras_page=docs/chap6_advanced_ctrl/nonlinearcontrol.html), [*Numerical Hopf normal form for delay-differential equations*, Sections 2–4](https://link.springer.com/article/10.1007/s11071-025-10958-y).
