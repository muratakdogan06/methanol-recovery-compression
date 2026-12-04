"""Separately written PR fugacity/state solver. Constants are shared inputs.

State-variable least squares below solves fugacity equalities; no EOS parameter
is estimated. Multiple starts check roots, not experimental-error minimization.
"""
from pathlib import Path
import json
import numpy as np
from scipy.optimize import least_squares
R=8.31446261815324
ROOT=Path(__file__).resolve().parent.parent
PARAM=json.loads((ROOT/'four_step_engineering_2026_11_09/08_property_parameters.json').read_text())
TC=np.array(PARAM['Tcs_K']);PC=np.array(PARAM['Pcs_Pa']);W=np.array(PARAM['omegas']);K=np.array(PARAM['PR_kij'])
def phi(z,T,P,liquid):
    z=np.asarray(z,float);z=z/z.sum()
    kappa=.37464+1.54226*W-.26992*W**2
    ai=.4572355289213822*(R*TC)**2/PC*(1+kappa*(1-np.sqrt(T/TC)))**2
    bi=.07779607390388846*R*TC/PC
    aij=np.sqrt(np.outer(ai,ai))*(1-K);a=z@aij@z;b=z@bi
    A=a*P/(R*T)**2;B=b*P/(R*T)
    roots=np.roots([1.,B-1,A-2*B-3*B*B,-A*B+B*B+B**3])
    real=sorted(v.real for v in roots if abs(v.imag)<1e-7 and v.real>B)
    if not real:raise ValueError('No physical cubic root')
    Z=real[0] if liquid else real[-1]
    lp=bi/b*(Z-1)-np.log(Z-B)-A/(2*np.sqrt(2)*B)*(2*aij@z/a-bi/b)*np.log((Z+(1+np.sqrt(2))*B)/(Z+(1-np.sqrt(2))*B))
    return lp,float(Z)
def bubble_roots(x,T,library_seed=None):
    x=np.array(x,float);idx=np.flatnonzero(x>0);xa=x[idx];n=len(idx)
    def decode(u):
        logits=np.r_[u[1:],0.];logits-=max(logits);yy=np.exp(logits);yy/=yy.sum()
        y=np.zeros(6);y[idx]=yy
        return np.exp(u[0]),y
    def fun(u):
        P,y=decode(u);ll,_=phi(x,T,P,True);lg,_=phi(y,T,P,False)
        return np.log(xa)+ll[idx]-np.log(y[idx])-lg[idx]
    starts=[]
    ys=np.full(n,.005/(n-1));ys[0]=.995
    for p in [1e5,1e6,1e7,1e8,3e8]:starts.append(np.r_[np.log(p),np.log(ys[:-1]/ys[-1])])
    if library_seed is not None:
        P,y=library_seed;ya=np.array(y)[idx];starts.append(np.r_[np.log(P),np.log(ya[:-1]/ya[-1])])
    candidates=[]
    for start in starts:
        sol=least_squares(fun,start,bounds=(np.r_[np.log(1e3),np.full(n-1,-35.)],np.r_[np.log(5e8),np.full(n-1,35.)]),xtol=1e-13,ftol=1e-13,gtol=1e-13,max_nfev=1000)
        P,y=decode(sol.x);ll,zl=phi(x,T,P,True);lg,zg=phi(y,T,P,False);err=float(max(abs(fun(sol.x))))
        distinct=float(max(abs(x-y)))
        # Reject trivial single-composition roots; require vapor molar volume > liquid.
        physical=err<1e-7 and distinct>1e-4 and zg>zl+1e-6
        candidates.append({'P_Pa':float(P),'y':y.tolist(),'max_logf_residual':err,'Z_liquid':zl,'Z_gas':zg,'max_y_minus_x':distinct,'nontrivial_VL_candidate':bool(physical),'nfev':sol.nfev})
    valid=[r for r in candidates if r['nontrivial_VL_candidate']]
    if not valid:return None,candidates
    # No selection by agreement with experiment: smallest nontrivial bubble pressure.
    return min(valid,key=lambda r:r['P_Pa']),candidates
