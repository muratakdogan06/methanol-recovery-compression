"""Local sensitivity only. Never modifies the canonical phase model."""
from pathlib import Path
import sys,json,math
import numpy as np
from scipy.optimize import root,brentq
from scipy.special import softmax,expit,logit
O=Path(__file__).resolve().parent;ROOT=O.parent
sys.path.insert(0,str(ROOT/'separation_calibration_2026_11_10'))
import phase_variant as m
theta=json.loads((ROOT/'separation_calibration_2026_11_10/03_fitted_parameters_locked.json').read_text())['theta']
def correction(T,anchor):
 if anchor is None:return 0.
 a,b=anchor['endpoints'];w=(1/T-1/a['T_K'])/(1/b['T_K']-1/a['T_K'])
 return (1-w)*math.log(a['H_fugacity_Pa'])+w*math.log(b['H_fugacity_Pa'])-math.log(m.source_H(5,2,T))
def liquid(x,T,P,anchor=None):
 x=np.asarray(x);out=m.liquid_logf(x,T,P,theta).copy();w=x[2]+x[3];s=x[2]/w;d=correction(T,anchor)
 out[5]+=s*d;out[2]+=(1-s)*x[5]/w*d;out[3]-=s*x[5]/w*d
 return out
def predict(T,s,Pinput=101325.,basis='partial',anchor=None):
 idx=np.array(([2] if s>0 else [])+([3] if s<1 else [])+[5])
 def unpack(u):
  xn=expit(u[0]);x=np.array([0,0,(1-xn)*s,(1-xn)*(1-s),0,xn]);y=np.zeros(6);y[idx]=softmax(np.r_[u[1:],0]);P=Pinput/y[5] if basis=='partial' else Pinput;return x,y,P
 def fun(u):
  x,y,P=unpack(u);return (liquid(x,T,P,anchor)-math.log(P)-m.gas_logphi(y,T,P))[idx]-np.log(y[idx])
 guesses=[]
 for j in idx[:-1]:
  f=s if j==2 else 1-s;g=m.gamma(T,s)[0 if j==2 else 1];guesses.append(math.log(f*g*m.OLD.PROPS.VaporPressures[j](T)/Pinput))
 H=math.exp(m.hm_and_derivative(T,s,theta)[0][5]+s*correction(T,anchor))
 sol=root(fun,np.r_[logit(Pinput/H),guesses],tol=1e-11);x,y,P=unpack(sol.x);err=float(max(abs(fun(sol.x))))
 if err>1e-7:raise RuntimeError('property root failure')
 return dict(xN2=float(x[5]),x=x.tolist(),y=y.tolist(),P_Pa=float(P),logf_residual=err)
def infer_endpoint(T,xn,pn=101325.):
 # In pure methanol the gas-standard-state derivative solvent term is zero.
 pv=m.OLD.PROPS.VaporPressures[2](T);v=m.OLD.PROPS.VolumeLiquids[2].T_dependent_property(T)
 def residual(P):
  y=np.array([0,0,1-pn/P,0,0,pn/P]);lp=m.gas_logphi(y,T,P)
  return math.log((P-pn))+lp[2]-math.log((1-xn)*pv)-v*(P-pv)/(m.R*T)
 P=brentq(residual,pn+pv*.5,pn+pv*2,xtol=1e-8);y=np.array([0,0,1-pn/P,0,0,pn/P]);lp=m.gas_logphi(y,T,P)
 return dict(T_K=T,xN2=xn,P_Pa=float(P),pN2_Pa=pn,H_fugacity_Pa=float(pn*math.exp(lp[5])/xn),H_partial_Pa=pn/xn,role='anchoring_not_validation')
def flash(F,anchor=None,T=298.15,P=101325.):
 F=np.asarray(F);total=sum(F);z=F/total;y=np.full(6,1/6)
 lf=liquid(z,T,P,anchor)
 for _ in range(500):
  logs=lf-math.log(P)-m.gas_logphi(y,T,P);mx=max(logs);q=np.exp(logs-mx);S=sum(q);yn=q/S
  if max(abs(yn-y))<1e-12:break
  y=.5*(y+yn)
 else:raise RuntimeError('bubble iteration')
 lnS=float(mx+math.log(S))
 if lnS<=0:return dict(F=F.tolist(),L=F.tolist(),V=[0.]*6,beta=0.,initial_bubble_log_normalization=lnS,status='all_liquid')
 x=z.copy();lnK=liquid(x,T,P,anchor)-np.log(x)-math.log(P)-m.gas_logphi(y,T,P)
 for it in range(1500):
  K=np.exp(lnK)
  def rr(b):return sum(z*(K-1)/(1+b*(K-1)))
  if not(rr(0)>0 and rr(1)<0):raise RuntimeError('no two-phase bracket')
  b=brentq(rr,0,1,xtol=1e-15);x=z/(1+b*(K-1));y=K*x;target=liquid(x,T,P,anchor)-np.log(x)-math.log(P)-m.gas_logphi(y,T,P);err=float(max(abs(target-lnK)))
  if err<1e-11:
   L=x*(1-b)*total;V=y*b*total
   if max(abs(F-L-V))>1e-9:raise RuntimeError('mass balance')
   return dict(F=F.tolist(),L=L.tolist(),V=V.tolist(),beta=float(b),T_K=T,P_Pa=P,initial_bubble_log_normalization=lnS,status='two_phase_ideal_contact',logf_residual=err,iterations=it+1)
  lnK=.5*(lnK+target)
 raise RuntimeError('contact convergence')
