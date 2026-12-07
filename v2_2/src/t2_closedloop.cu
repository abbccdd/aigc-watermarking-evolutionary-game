__device__ double clip(double x, double lo=0., double hi=1.) {
    return fmin(hi, fmax(lo, x));
}

__device__ double logistic(double x) { return 1. / (1. + exp(-x)); }
__device__ double square(double x) { return x*x; }

// Counter-based audit stream. Policy and SDE step do not enter the counter.
__device__ double uniform(unsigned long long key) {
    key += 0x9e3779b97f4a7c15ULL;
    key = (key ^ (key >> 30)) * 0xbf58476d1ce4e5b9ULL;
    key = (key ^ (key >> 27)) * 0x94d049bb133111ebULL;
    return ((key ^ (key >> 31)) >> 11) * 0x1p-53;
}

struct BenchConfig {
    double alpha, beta, eta, xi, f0, gain, mu_fp, sx, sz, c_xi, truth_price;
    double x_ref, cw, cg, sa, fine_max, w, e, z0, proposition2, truth_ratio;
    double wor_high, wor_mix;
    double rate[11];
};

extern "C" __global__ void benchmark(const double* noise, const double* initial,
    const BenchConfig* cfg, double* output, int paths, int stride, int clock,
    int steps, int pilot, int methods) {
    int id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= paths*methods) return;
    int path = id % paths, method = id / paths;
    const double alpha=cfg->alpha, beta=cfg->beta, d=alpha-beta, xi=cfg->xi;
    const double sx=cfg->sx, sz=cfg->sz, uref=1.-cfg->x_ref;
    const bool truth=method==7, report=method==9, oracle=method==10;
    const int n=32, periods=steps/clock;
    const double dt=stride*.00625, interval=clock*dt, decay=exp(-interval/.4);
    const double ema_weight=-expm1(-interval/.4), discount=exp(-.06*dt);
    const double href=cfg->eta*(1.-cfg->z0);
    const double anchor=report ? alpha*(1.-href)*uref+beta*cfg->x_ref : uref;
    double v=log(initial[path]/(1.-initial[path])), vz=log(cfg->z0/(1.-cfg->z0));
    double control=uref, hhat=.5, cov=.05, ema=uref;
    double rw=0., cw=0., fw=0., cr=0., fc=0., j=0., effective_p=cfg->w*xi;
    double expected=0., realized=0., audit_rate=0., average_k=0., omissions=0.;
    double p=0., p1=0., fine=0., instant_discount=1., fine_cap_rate=0., fp_loss=0.;
    const double unit=truth ? cfg->truth_price : 1.;
    for (int t=0; t<steps; ++t) {
        const double x=logistic(v), u=logistic(-v);
        const double z=logistic(vz), h=cfg->eta*logistic(-vz);
        if (t%clock==0) {
            unsigned long long key=(1ULL+pilot)*0x51ed2705ULL+42ULL;
            key=(key<<30)+(unsigned long long)path*65536ULL+(t/clock)*128ULL;
            p=cfg->rate[method];
            if (method==2 && uniform(key+64)<cfg->wor_mix) p=cfg->wor_high;
            if (method==5) {
                double s=beta+d*control, sup=hhat*alpha*control;
                double q=sup/(1.-s+sup);
                p=clip(p*sqrt(.05+q*(1.-q)),.0001,1.);
            }
            if (truth) {
                p1=clip(p*cfg->truth_ratio,.0001,1.);
                p=clip(p,.0001,1.);
            }
            double a=alpha*u*(1.-h), b=alpha*u, cc=b+beta*x;
            double e=cc+(1.-alpha)*u;
            unsigned int supmask=0;
            int r=0, l=0, reviewed=0, recovered=0, r1=0, a0=0, a1=0;
            for (int k=0; k<n; ++k) {
                double val=uniform(key+2*k), review=uniform(key+2*k+1);
                const bool rp=(val<a)||(val>=b && val<cc);
                const bool violation=(val<b)||(val>=cc && val<e);
                const bool sup=(val>=a && val<b);
                if (rp) {
                    ++r;
                    if (review<p1) { ++r1; a1+=violation; }
                } else {
                    supmask |= (unsigned int)sup<<l;
                    ++l;
                    if (review<p) { ++reviewed; recovered+=sup; a0+=violation; }
                }
            }
            if (method==2) {
                reviewed=l ? max(1,(int)ceil(p*l)) : 0;
                unsigned int prefix=reviewed==n ? ~0U : (1U<<reviewed)-1U;
                recovered=__popc(supmask & prefix);
            }
            effective_p=method==2 && l ? (double)reviewed/l : p;
            double supp=(double)recovered/(n*p), ps=(double)r/n+supp;
            if (method==1 || method==2) {
                const double ratio=reviewed ? (double)recovered/reviewed : .5;
                supp=l*ratio/n;
                ps=(double)r/n+supp;
            }
            double raw=(ps-beta)/d;
            if (truth) {
                raw=(l*(reviewed ? (double)a0/reviewed : .5)+
                     r*(r1 ? (double)a1/r1 : .5))/n;
            }
            if (report) raw=(double)r/n;
            if (oracle) raw=u;
            double signal=raw;
            const double u_prior=control;
            const double ps_prior=beta+d*u_prior, sup_prior=alpha*u_prior*hhat;
            const double htvar=(ps_prior*(1.-ps_prior)+(1./p-1.)*sup_prior)/(n*d*d);
            double kt=1.;
            if (method==3) {
                ema=decay*ema+ema_weight*raw;
                signal=ema;
                kt=ema_weight;
            }
            if (method==4) {
                cov+=.0025*interval;
                kt=cov/(cov+htvar);
                signal=u_prior+kt*(raw-u_prior);
                cov*=(1.-kt);
            }
            if (method==6 || method==8) {
                const double reported=(double)r/n;
                const double rp_prior=ps_prior-sup_prior;
                const double bias=rp_prior-u_prior;
                const double rvar=rp_prior*(1.-rp_prior)/n;
                const double shared=rp_prior*(1.-ps_prior)/(n*d);
                const double lambda=method==8 ? .35 :
                    clip((htvar-shared)/fmax(htvar+rvar+bias*bias-2.*shared,1e-15));
                signal=(1.-lambda)*raw+lambda*reported;
                kt=lambda;
            }
            control=clip(signal);
            if (!truth && !report && !oracle) {
                double h_obs=clip(supp/(alpha*fmax(clip(raw),.05)));
                hhat=decay*hhat+ema_weight*h_obs;
            }
            fine=clip(cfg->f0+cfg->gain*(control-anchor),0.,cfg->fine_max);
            const double cost=unit*(method==2 ? reviewed : p*l+p1*r)/n;
            expected+=interval*instant_discount*cfg->c_xi*cost;
            realized+=interval*instant_discount*cfg->c_xi*unit*(reviewed+r1)/n;
            audit_rate+=effective_p/periods;
            average_k+=kt/periods;
            rw+=square(raw-u)/periods;
            cw+=square(clip(raw)-u)/periods;
            fw+=square(control-u)/periods;
            cr+=(raw<0. || raw>1.)/(double)periods;
            fc+=(signal<0. || signal>1.)/(double)periods;
            omissions+=(l>0 && reviewed==0)/(double)periods;
            fine_cap_rate+=(fine==0. || fine==cfg->fine_max)/(double)periods;
        }
        if (oracle) fine=clip(cfg->f0+cfg->gain*(u-uref),0.,cfg->fine_max);
        const double delta=truth ? alpha*cfg->e*(1.-h)+(1.-alpha*cfg->e*(1.-h))*p
                                      -beta*cfg->e*(1.-p1)
                                 : alpha*(cfg->e*(1.-h)+effective_p*h)-beta*cfg->e;
        const double false_rate=beta*cfg->e*(truth ? 1.-p1 : 1.);
        const double fp=cfg->mu_fp*false_rate*square(fine)/8.;
        const double loss=2.6*u+cfg->cw*x+fp*x+cfg->cg+cfg->sa*(1.-h);
        double dw=0., dz=0.;
        for (int k=0; k<stride; ++k) {
            int idx=((t*stride+k)*2)*paths+path;
            dw+=noise[idx]; dz+=noise[idx+paths];
        }
        v+=(delta*fine-cfg->cw+sx*sx*(x-.5))*dt+sx*dw;
        if (sz>0.) {
            const double audit_gap=cfg->proposition2 ? .45*(.25-x)+.35*(xi-.35)*u
                                                     : alpha*(1.-2.*effective_p)*(x-.4);
            vz+=(audit_gap+sz*sz*(z-.5))*dt+sz*dz;
        }
        const double xn=logistic(v), un=logistic(-v), hn=cfg->eta*logistic(-vz);
        const double fn=oracle ? clip(cfg->f0+cfg->gain*(un-uref),0.,cfg->fine_max) : fine;
        const double fpn=cfg->mu_fp*false_rate*square(fn)/8.;
        const double loss_next=2.6*un+cfg->cw*xn+fpn*xn+cfg->cg+cfg->sa*(1.-hn);
        j-=.5*dt*instant_discount*(loss+discount*loss_next);
        fp_loss+=.5*dt*instant_discount*(fp*x+discount*fpn*xn);
        instant_discount*=discount;
    }
    const double row[]={rw,cw,fw,cr,fc,j-expected,logistic(v),expected,realized,
        audit_rate,average_k,omissions,logistic(vz),fine_cap_rate,fp_loss};
    for (int k=0; k<15; ++k) output[id*15+k]=row[k];
}

extern "C" __global__ void hopf(const double* noise,const double* cfg,double* out,
    int paths,int stride,int steps,int cells,int sample,int records) {
    int id=blockIdx.x*blockDim.x+threadIdx.x;
    if (id>=paths*cells) return;
    const int row=id/paths, path=id%paths;
    const double* p=cfg+row*11;
    const double a=p[0], b=p[1], h=p[2], xi=p[3], z0=1.-h;
    const double gain=p[4], tau=p[5], lambda=p[6], sig=p[7];
    const double dt=.00625*stride, a1=p[8], f0=p[9], eps=p[10];
    const double delta0=a*(1.-h*(1.-xi))-b, ds=a-b;
    const double v0=log(z0/(1.-z0));
    double vx=eps, vz=v0, y=0.;
    for(int t=0;t<=steps;t++) {
        double x=logistic(vx), u=logistic(-vx), z=logistic(vz);
        if(t%sample==0) out[id*records+t/sample]=x-.5;
        if(t==steps) break;
        double r=b+(ds-(1.-z)*a)*u;
        double r0=b+(ds-h*a)*.5;
        double input=(1.-lambda)*(u-.5)+lambda*(r-r0);
        double f=clip(f0+gain*(tau>0 ? y : input),0.,6.);
        double d=a*(1.-(1.-z)*(1.-xi))-b;
        double wx=0., wz=0.;
        for(int k=0;k<stride;k++) {
            int i=((t*stride+k)*2)*paths+path;
            wx+=noise[i]; wz+=noise[i+paths];
        }
        vx+=(d*f-delta0*f0+sig*sig*(x-.5))*dt+sig*wx;
        vz+=(a1*(x-.5)+sig*sig*(z-.5))*dt+sig*wz;
        if(tau>0) y+=(-expm1(-dt/tau))*(input-y);
    }
}

extern "C" __global__ void hopf_ledger(const double* noise,const double* params,
    const double* configs,double* out,int paths,int steps,int cells,int sample,int records) {
    int id=blockIdx.x*blockDim.x+threadIdx.x;
    if(id>=paths*cells) return;
    int path=id%paths;
    const double* p=configs+(id/paths)*10;
    const double w0=p[0], x0=p[1], z0=p[2], r0=p[3], gain=p[4], tau=p[5], shrink=p[6];
    const double sigma=p[7], eps=p[8], cap=p[9], dt=.00625;
    const bool boundary=w0==1.;
    const double weight=-expm1(-dt/tau);
    double vw=boundary ? 0. : log(w0/(1.-w0));
    double vx=log(x0/(1.-x0))+eps, vz=log(z0/(1.-z0)), q=0.;
    for(int t=0;t<=steps;++t) {
        const double w=boundary ? 1. : logistic(vw), x=logistic(vx), z=logistic(vz);
        if(t%sample==0) {
            double* row=out+(id*records+t/sample)*3;
            row[0]=x-x0; row[1]=w-w0; row[2]=z-z0;
        }
        if(t==steps) break;
        const double u=logistic(-vx), h=params[2]*logistic(-vz);
        const double report=params[0]*(1.-h)*u+params[1]*x;
        const double input=(1.-shrink)*(u-(1.-x0))+shrink*(report-r0);
        double gap[3];
        const double fine=params[5]+gain*q;
        const double q_legal=q+(clip(fine,0.,cap)-fine)/gain;
        ledger(w,x,z,q_legal,gain,params,gap);
        const double* dw=noise+(t*3)*paths+path;
        if(!boundary) vw+=(gap[0]+square(sigma)*(w-.5))*dt+sigma*dw[0];
        vx+=(gap[1]+square(sigma)*(x-.5))*dt+sigma*dw[paths];
        vz+=(gap[2]+square(sigma)*(z-.5))*dt+sigma*dw[2*paths];
        q+=weight*(input-q);
    }
}
