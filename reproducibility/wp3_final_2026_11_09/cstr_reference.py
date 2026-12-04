"""Steady CSTR adapters. No fitted parameters or physical transient claims.

The pseudo-time relaxation solves F=Fin+W nu r(F/sum(F)). Its convergence
is checked by the steady residual, not by elapsed pseudo-time alone.
"""
from pathlib import Path
import importlib.util
import numpy as np
from scipy.integrate import solve_ivp

ROOT=Path(__file__).resolve().parents[1]
def module(name,path):
 s=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
primary=module('fixed_pfr_rates',ROOT/'reactor_pilot_2026_11_05/reactor.py')
independent=module('separate_bar_rates',ROOT/'conditional_pilot_execution_2026_11_05/independent_reference.py')

def solve_primary(T,P,Fin,W,model):
 f0=np.asarray(Fin,float);scale=f0.sum();z0=f0/scale;tau=W/scale
 kin=primary.Kinetics(T,P,model);nu=primary.NU
 mintrial=0.
 def rhs(t,x):
  nonlocal mintrial
  z=z0+nu@x;mintrial=min(mintrial,float(z.min()))
  if z.min() < -1e-8:raise ValueError('Negative trial in CSTR extent adapter')
  stage=np.maximum(z,0.)
  return tau*kin.rates(stage/stage.sum())-x
 sol=solve_ivp(rhs,(0.,250.),[0.,0.],method='DOP853',rtol=1e-10,atol=2e-13,first_step=1e-5,max_step=.25)
 if not sol.success:raise RuntimeError(sol.message)
 z=z0+nu@sol.y[:,-1];F=scale*z
 residual=F-f0-W*(nu@kin.rates(F/F.sum()))
 if F.min() < -1e-12 or np.max(abs(residual))/scale>1e-8:raise ValueError('CSTR primary residual/physical failure')
 return {'F':F.tolist(),'relative_steady_residual':float(np.max(abs(residual))/scale),'min_trial':mintrial,'min_accepted':float(np.min(z0[:,None]+nu@sol.y)),'nfev':sol.nfev}

def solve_secondary(T,P,Fin,W,model):
 # Independent six-component balance, separate kinetic transcription in bar.
 f0=np.array(Fin,float);s=f0.sum();b=f0/s;beta=W/s
 ref=independent.Reference(T,P,model);mintrial=0.
 def rhs(t,z):
  nonlocal mintrial
  mintrial=min(mintrial,float(z.min()))
  if z.min() < -1e-8:raise ValueError('Negative trial in CSTR species adapter')
  c=np.maximum(z,0.);rm,rr=ref.rates(c/c.sum())
  q=np.array([-rm-rr,-3*rm-rr,rm,rm+rr,rr,0.])
  return b-z+beta*q
 # Finite differencing around zero products may create roundoff-scale stages;
 # only rate evaluation stages are bounded; accepted states are not clipped.
 sol=solve_ivp(rhs,(0.,250.),b,method='Radau',rtol=2e-10,atol=2e-13,first_step=1e-5,max_step=.5)
 if not sol.success:raise RuntimeError(sol.message)
 F=s*sol.y[:,-1];res=rhs(250.,sol.y[:,-1])
 if F.min() < -1e-12 or abs(res).max()>1e-8:raise ValueError('CSTR secondary residual/physical failure')
 return {'F':F.tolist(),'relative_steady_residual':float(abs(res).max()),'min_trial':mintrial,'min_accepted':float(sol.y.min()),'nfev':sol.nfev}
