"""Portable replay of archived calculations. No fitting or external project paths."""
from pathlib import Path
import sys,json,csv,hashlib,math,importlib.util
import numpy as np
from scipy.optimize import brentq
R=Path(__file__).resolve().parent
sys.dont_write_bytecode=True
sys.path.insert(0,str(R/'separation_calibration_2026_11_10'))
sys.path.insert(0,str(R/'n2_solubility_check_2026_11_11'))
import phase_variant as m
import n2_local as n
def module(name,path):
 s=importlib.util.spec_from_file_location(name,path);x=importlib.util.module_from_spec(s);s.loader.exec_module(x);return x
cstr=module('cstr_replay',R/'wp3_final_2026_11_09/cstr_reference.py')
def js(p):return json.loads((R/p).read_text())
def read(p):
 with (R/p).open() as f:return list(csv.DictReader(f))
checks=[]
def ck(name,ok,detail=None):
 checks.append({'check':name,'pass':bool(ok),'detail':detail})
 if not ok:raise AssertionError(name+': '+str(detail))
for p,h in js('INPUT_SHA256.json').items():ck('Input hash '+p,hashlib.sha256((R/p).read_bytes()).hexdigest()==h)
targets=read('data/stationary_inputs64.csv');pred=read('data/stationary_predictions128.csv')
species=['CO2','H2','MeOH','H2O','CO','N2'];worst=0.
for pr in pred:
 tar=next(x for x in targets if x['flow_case']==pr['flow_case'] and x['source_No']==pr['source_No'])
 fin=np.array([float(tar['Fin_'+s]) for s in species]);f=np.array([float(pr['pred_F_'+s]) for s in species]);y=f/f.sum();T=float(pr['T_K']);P=float(pr['P_Pa']);W=float(pr['W_kg']);model=pr['model']
 a=cstr.primary.Kinetics(T,P,model).rates(y);b=cstr.independent.Reference(T,P,model).rates(y)
 ck('Rate transcription '+str(len(checks)),np.allclose(a,b,rtol=1e-9,atol=1e-13))
 residual=max(abs(f-fin-W*(cstr.primary.NU@a)))/sum(fin);worst=max(worst,residual)
 ck('Stationary balance '+str(len(checks)),residual<=1e-8,residual)
 # Re-solve the eight matched states for both models under the primary convention.
 if pr['flow_case']=='ORIGINAL_NORM_REUSE2025' and int(pr['source_No'])<=8:
  u=cstr.solve_primary(T,P,fin,W,model);v=cstr.solve_secondary(T,P,fin,W,model)
  ck('Re-solved primary '+pr['source_No']+'/'+model,np.allclose(u['F'],f,rtol=1e-8,atol=1e-11))
  ck('Re-solved secondary '+pr['source_No']+'/'+model,np.allclose(v['F'],f,rtol=1e-8,atol=1e-11))
  print('CSTR replay',pr['source_No'],model,flush=True)

th=js('separation_calibration_2026_11_10/03_fitted_parameters_locked.json')['theta']
anchor=js('n2_solubility_check_2026_11_11/10_Tokunaga_sensitivity_anchor.json');MW=np.array(m.OLD.MW);T=298.15;LP=101325.;DOSE=.0001894120324883419
def flash(F,P,seed):
 F=np.array(F);total=sum(F);z=F/total;x=np.array(seed['L']);x/=sum(x);y=np.array(seed['V']);y/=sum(y);lk=np.log(y/x)
 for it in range(1500):
  K=np.exp(lk)
  def rr(b):return float(sum(z*(K-1)/(1+b*(K-1))))
  if not(rr(0)>0 and rr(1)<0):raise RuntimeError('No two-phase bracket')
  b=brentq(rr,0,1,xtol=1e-14);x=z/(1+b*(K-1));y=K*x
  target=m.liquid_logf(x,T,P,th)-np.log(x)-math.log(P)-m.gas_logphi(y,T,P)
  if max(abs(target-lk))<1e-10:return x*(1-b)*total,y*b*total
  lk=.5*(lk+target)
 raise RuntimeError('Flash convergence')
states=js('data/fuel_matched_pairs_2026_11_12__04_states96.json');cases=read('data/data__02_source_product_cases96.csv')
cache={};max_q=0.;max_purity=0.;max_e=0.
for i,s in enumerate(states):
 key=(s['pair_id'],s['flow_case'],s['branch'],s['P_bar']);F=np.array(s['F']);feed=np.array(s['fresh_feed']);con=float(s['contraction'])
 if key not in cache:
  hp,_=flash(F,float(s['P_bar'])*1e5,s['HP']);lp,_=flash(hp,LP,s['LP']);col=m.OLD.column(float(lp[2]),float(lp[3]));pre=col['methanol_product_mol'];cf=lp/pre;cf[2]=1.;cf[3]=col['water_product_mol']/pre;cf[5]+=DOSE;cache[key]=(pre,cf)
 pre,cf=cache[key];contact=n.flash(cf,anchor if s['contact_variant'].startswith('Tokunaga') else None);L=np.array(contact['L']);q=pre*L[2]*con;purity=L[2]*MW[2]/(L@MW)
 fresh=sum(feed[j]*m.OLD.compress_species(j,30. if j==1 else 1.,s['P_bar'],.75) for j in [0,1,5]);carrier=DOSE*pre*con*m.OLD.compress_species(5,1.,1.01325,.75);e=(fresh+carrier)/(q*MW[2]/1000)/3.6e6
 saved=next(x for x in cases if x['pair_id']==s['pair_id'] and x['flow_case']==s['flow_case'] and x['branch']==s['branch'] and int(x['P_bar'])==s['P_bar'] and x['contact_variant']==s['contact_variant'])
 max_q=max(max_q,abs(q-float(saved['final_MeOH_mol_per_fresh'])));max_purity=max(max_purity,abs(purity-float(saved['product_mass_purity'])));max_e=max(max_e,abs(e-float(saved['accounted_compression_kWh_kg'])))
 ck('Product replay '+str(i+1),abs(purity-float(saved['product_mass_purity']))<2e-9 and abs(q-float(saved['final_MeOH_mol_per_fresh']))<2e-9 and abs(e-float(saved['accounted_compression_kWh_kg']))<2e-6)
 if (i+1)%12==0:print('Product replay',i+1,'of',len(states),flush=True)
dec=read('data/data__01_formation_recovery_decomposition32.csv')
for r in dec:ck('Factorization '+str(len(checks)),abs(float(r['R_model_final'])/float(r['R_reference_final'])-float(r['A_W'])*float(r['A_F'])*float(r['A_rho']))<1e-12)
flashrows=read('data/06_pressure_cases72.csv');transfer=read('data/17_Javed_product_cases72.csv')
ck('Flash screen 69/72',len(flashrows)==72 and sum(r['numerically_on_spec']=='True' for r in flashrows)==69)
passed=[r for r in transfer if r['numerically_on_spec']=='True'];ck('Transfer screen 16/72 source only',len(transfer)==72 and len(passed)==16 and all(r['branch']=='SOURCE_REPORTED' for r in passed))
report={'status':'PASS','checks':len(checks),'stationary_rows_verified':len(pred),'matched_state_model_combinations_resolved_twice':16,'nominal_product_outputs_recalculated':len(states),'max_stationary_balance_relative_residual':worst,'max_product_mol_per_fresh_difference':max_q,'max_purity_fraction_difference':max_purity,'max_specific_work_kWh_kg_difference':max_e,'limitations':'Saved flash-pressure/source-transfer phase states are supplied; default replay reconstructs their metrics/counts but does not re-solve both full phase blocks. No regression refit. No experimental validation.'}
(R/'REPLAY_REPORT.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2),flush=True)
