"""Bounded NRTL/Henry liquid with consistent solvent-standard-state derivatives.

Gas Henry temperature functions and fixed binary solvent NRTL are source inputs.
This is a phase model, not a caloric/column/process model.
"""
from pathlib import Path
import importlib.util,json,math
import numpy as np
from scipy.optimize import brentq
from thermo.interaction_parameters import IPDB
from chemicals.solubility import Henry_pressure
ROOT=Path(__file__).resolve().parent.parent
spec=importlib.util.spec_from_file_location('original_unchanged_property_model',ROOT/'four_step_engineering_2026_11_09/process_model.py');OLD=importlib.util.module_from_spec(spec);spec.loader.exec_module(OLD)
R=8.31446261815324;TREF=298.15;GASES=[0,1,4,5];SOLVENTS=[2,3]
CAS=OLD.CAS
HCOEFF={i:{j:IPDB.tables['PRTranslated Henry Best' if j==2 else 'Sander T dep'][CAS[i]+' '+CAS[j]] for j in SOLVENTS} for i in GASES}
BASE_CO2=[math.log(Henry_pressure(TREF,**{k:HCOEFF[0][2][k] for k in 'ABCDEF'})),-2.,0.]
def source_H(i,j,T):return Henry_pressure(T,**{k:HCOEFF[i][j][k] for k in 'ABCDEF'})
def gamma(T,s):return np.array(OLD.gammas(float(T),float(s)))
def hm_and_derivative(T,s,theta):
 lnH=np.zeros(6);der=np.zeros(6)
 for i in GASES:
  hm=math.log(source_H(i,2,T));hw=math.log(source_H(i,3,T));delta=0.
  if theta is not None:
   if i==0:hm=theta[0]+theta[1]*1000*(1/T-1/TREF);delta=theta[2]
   if i==1:hm+=theta[3]
  lnH[i]=s*hm+(1-s)*hw+delta*s*(1-s);der[i]=hm-hw+delta*(1-2*s)
 return lnH,der
def liquid_logf(x,T,P,theta):
 x=np.array(x,float);w=x[2]+x[3]
 if w<=0 or min(x)<0:raise ValueError('Requires positive solvent and nonnegative species')
 s=x[2]/w;g=gamma(T,s);lh,d=hm_and_derivative(T,s,theta)
 out=lh.copy();coupling=sum(x[i]*d[i] for i in GASES)/w
 for k,j in enumerate(SOLVENTS):
  pv=OLD.PROPS.VaporPressures[j](T);v=OLD.PROPS.VolumeLiquids[j].T_dependent_property(T)
  out[j]=math.log(pv)+math.log(g[k])+v*(P-pv)/(R*T)+(1-s if j==2 else -s)*coupling
 active=x>0;out[active]+=np.log(x[active]);out[~active]=-np.inf
 return out
def gas_logphi(y,T,P):return np.log(OLD.G.to(T=T,P=P,zs=list(y)).phis())
def vapor_normalization(x,T,P,theta):
 active=np.array(x)>0;y=np.zeros(6);y[active]=.005/max(1,active.sum()-1)
 # These checks concern CO2-saturated solvents. Begin on the CO2-rich vapor
 # branch, not a dense solvent-rich composition at the same total pressure.
 y[0]=.995;y/=sum(y);lf=liquid_logf(x,T,P,theta)
 for it in range(200):
  logs=lf[active]-math.log(P)-gas_logphi(y,T,P)[active];mx=max(logs);q=np.exp(logs-mx);s=sum(q);yy=np.zeros(6);yy[active]=q/s
  err=max(abs(yy-y));y=.5*(y+yy)
  if err<1e-12:return float(mx+math.log(s)),yy
 raise RuntimeError('Vapor iteration did not converge')
def co2_x(T,P,s,theta):
 def fun(xc):
  x=[xc,0,(1-xc)*s,(1-xc)*(1-s),0,0]
  return vapor_normalization(x,T,P,theta)
 # At vanishingCO2, a solvent-rich single-phase continuation can occur.
 # Find a sign change on the noncondensable-rich branch; never pick by data fit.
 last=None;interval=None
 for xc in np.geomspace(1e-6,.30,90):
  value,y=fun(float(xc))
  if y[0]<=.5:last=None;continue
  if last is not None and last[1]<0<=value:interval=(last[0],float(xc));break
  last=(float(xc),value)
 if interval is None:raise RuntimeError('No noncondensable-rich CO2 solubility bracket found')
 root=brentq(lambda x:fun(x)[0],*interval,xtol=2e-13)
 return root
def h2_from_observed_binary(T,Pinput,x_observed=None,theta=None,basis='component',model='new'):
 # Given measured x, infer Henry constant for analytical intercept calibration.
 # Otherwise solve dilute binaryH2/MeOH equilibrium; no re-labelling partialP.
 H=math.exp(hm_and_derivative(T,1.,theta)[0][1]);pv=OLD.PROPS.VaporPressures[2](T)
 def state_from_x(x):
  P=Pinput+pv if basis=='component' else Pinput
  for _ in range(200):
   yg=Pinput/P if basis=='component' else None
   if basis=='total':
    # Simultaneous iteration of vaporMeOH at fixed totalP.
    yg=1-pv/P if _==0 else yg_last
   y=np.array([0.,yg,1-yg,0.,0.,0.]);lp=gas_logphi(y,T,P)
   v=OLD.PROPS.VolumeLiquids[2].T_dependent_property(T)
   fM=(1-x)*pv*math.exp(v*(P-pv)/(R*T))
   if model=='old':
    xx=[0.,x,1-x,0.,0.,0.];ll=np.log(OLD.L.to(T=T,P=P,zs=xx).phis());fM=(1-x)*P*math.exp(ll[2])
   if basis=='component':
    pn=Pinput+fM/math.exp(lp[2]);diff=abs(pn/P-1);P=.5*(P+pn)
   else:
    yn=1-fM/(P*math.exp(lp[2]));diff=abs(yn-yg);yg_last=.5*(yg+yn)
   if diff<1e-12:break
  else:raise RuntimeError('Binary vapor pressure solve failed')
  yg=Pinput/P if basis=='component' else yg_last;y=np.array([0.,yg,1-yg,0.,0.,0.]);lp=gas_logphi(y,T,P)
  fH=P*yg*math.exp(lp[1])
  if model=='old':fLH=x*P*math.exp(float(OLD.L.to(T=T,P=P,zs=[0.,x,1-x,0.,0.,0.]).lnphis()[1]))
  else:fLH=x*H
  return math.log(fLH/fH),P,fH
 if x_observed is not None:
  _,P,fH=state_from_x(x_observed);return math.log(fH/x_observed)-math.log(source_H(1,2,T))
 root=brentq(lambda x:state_from_x(x)[0],1e-10,.05,xtol=2e-13)
 return root
def old_co2_x(T,P,s):
 def fun(xc):
  x=np.array([xc,0,(1-xc)*s,(1-xc)*(1-s),0,0]);active=x>0;y=np.array([.98,0,.01,.01,0,0]);y[~active]=0;y/=sum(y)
  lf=np.log(x[active])+np.log(OLD.L.to(T=T,P=P,zs=x.tolist()).phis())[active]
  for _ in range(200):
   q=np.exp(lf-gas_logphi(y,T,P)[active]);total=sum(q);yy=np.zeros(6);yy[active]=q/total
   if max(abs(yy-y))<1e-12:return math.log(total),yy
   y=.5*(y+yy)
  raise RuntimeError('Old PR vapor iteration failed')
 last=None;interval=None
 for xc in np.geomspace(1e-6,.30,90):
  value,y=fun(float(xc))
  if y[0]<=.5:last=None;continue
  if last is not None and last[1]<0<=value:interval=(last[0],float(xc));break
  last=(float(xc),value)
 if interval is None:raise RuntimeError('No originalPR noncondensable-rich bracket found')
 return brentq(lambda x:fun(x)[0],*interval,xtol=2e-13)
def ternary_h2(T,P,xc,yc,yh,theta=None,model='new'):
 y=[yc,yh,1-yc-yh,0.,0.,0.];fH=P*yh*math.exp(gas_logphi(y,T,P)[1])
 if model=='new':return fH/math.exp(hm_and_derivative(T,1.,theta)[0][1])
 def fun(xh):return math.log(xh*P)+float(OLD.L.to(T=T,P=P,zs=[xc,xh,1-xc-xh,0.,0.,0.]).lnphis()[1])-math.log(fH)
 return brentq(fun,1e-10,.05,xtol=2e-13)
