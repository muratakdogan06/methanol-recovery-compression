"""Bounded single-pass preliminary process model, not a plant-validated flowsheet.

PR flashes retain all six components. The binary FUG polishing estimate
does not validate handling of noncondensable liquid carryover: expose it and
keep the complete-product-validation gate closed. No fitted process results.
"""
from functools import lru_cache
import numpy as np
from scipy.optimize import brentq
from thermo import ChemicalConstantsPackage,CEOSGas,CEOSLiquid,PRMIX,FlashVL,NRTL,GibbsExcessLiquid,IdealGas
from thermo.interaction_parameters import IPDB
R=8.31446261815324
def configure_species(ids):
 global IDS,C,PROPS,CAS,MW,KIJ,EOS,G,L,FLASH
 IDS=list(ids);C,PROPS=ChemicalConstantsPackage.from_IDs(IDS)
 CAS=C.CASs;MW=np.array(C.MWs)
 KIJ=IPDB.get_ip_symmetric_matrix('ChemSep PR',CAS,'kij')
 EOS=dict(Tcs=C.Tcs,Pcs=C.Pcs,omegas=C.omegas,kijs=KIJ)
 G=CEOSGas(PRMIX,eos_kwargs=EOS,HeatCapacityGases=PROPS.HeatCapacityGases)
 L=CEOSLiquid(PRMIX,eos_kwargs=EOS,HeatCapacityGases=PROPS.HeatCapacityGases)
 FLASH=FlashVL(C,PROPS,G,L)
configure_species(['carbon dioxide','hydrogen','methanol','water','carbon monoxide','nitrogen'])
BC,BP=ChemicalConstantsPackage.from_IDs(['methanol','water'])
BI=IPDB.get_ip_asymmetric_matrix('ChemSep NRTL',BC.CASs,'bij')
AL=IPDB.get_ip_symmetric_matrix('ChemSep NRTL',BC.CASs,'alphaij')
def nrtl(T,x):return NRTL(T=T,xs=[x,1-x],tau_bs=BI,alpha_cs=AL)
def gammas(T,x):return np.array(nrtl(T,x).gammas())
def p_sats(T):return np.array([f(T) for f in BP.VaporPressures])
@lru_cache(maxsize=10000)
def bubble(x,P=101325.):
 x=float(x)
 t=brentq(lambda T:np.dot([x,1-x],gammas(T,x)*p_sats(T))-P,270,420,xtol=2e-10)
 y=np.array([x,1-x])*gammas(t,x)*p_sats(t)/P
 return t,float(y[0])
def hliq(T,x):
 phase=GibbsExcessLiquid(VaporPressures=BP.VaporPressures,HeatCapacityGases=BP.HeatCapacityGases,
  GibbsExcessModel=nrtl(T,x),EnthalpyVaporizations=BP.EnthalpyVaporizations,
  HeatCapacityLiquids=BP.HeatCapacityLiquids,use_Hvap_caloric=True,T=T,P=101325.,zs=[x,1-x])
 return phase.H()
def hgas_binary(T,x):return IdealGas(HeatCapacityGases=BP.HeatCapacityGases,T=T,P=101325.,zs=[x,1-x]).H()
def dew(y,P=101325.):
 x=brentq(lambda xx:bubble(float(xx),P)[1]-y,1e-12,1-1e-12,xtol=1e-12)
 return bubble(float(x),P)[0]
def column(Fm,Fw):
 """Saturated-liquid feed, FUG stage constraint; algebraic mass/energy closure."""
 F=Fm+Fw;z=Fm/F
 wD=.9995;xd=(wD/BC.MWs[0])/(wD/BC.MWs[0]+(1-wD)/BC.MWs[1])
 D=.99*Fm/xd;B=F-D;xb=(Fm-D*xd)/B
 if not (0<xb<z<xd<1):raise ValueError('binary column specification infeasible')
 tF,_=bubble(float(z));tD,_=bubble(float(xd));tB,_=bubble(float(xb))
 alphas=[]
 for x,t in [(z,tF),(xd,tD),(xb,tB)]:
  k=gammas(t,x)*p_sats(t)/101325.;alphas.append(k[0]/k[1])
 alpha=float(np.exp(np.mean(np.log(alphas))))
 nmin=np.log((xd/(1-xd))*((1-xb)/xb))/np.log(alpha)
 N=20
 if nmin>=N:raise ValueError('20 ideal stages below Fenske minimum')
 # Underwood: sum alpha*z/(alpha-theta)=1-q=0 for q=1.
 theta=alpha/(1+z*(alpha-1))
 rmin=alpha*xd/(alpha-theta)+(1-xd)/(1-theta)-1
 Y=(N-nmin)/(N+1)
 def gilliland(X):return 1-np.exp((1+54.4*X)/(11+117.2*X)*(X-1)/np.sqrt(X))
 X=brentq(lambda X:gilliland(X)-Y,1e-10,1-1e-10)
 reflux=(rmin+X)/(1-X);V=(reflux+1)*D
 tdv=dew(float(xd));qc=V*(hgas_binary(tdv,xd)-hliq(tD,xd))
 qreb=qc+D*hliq(tD,xd)+B*hliq(tB,xb)-F*hliq(tF,z)
 qfeed=F*(hliq(tF,z)-hliq(298.15,z))
 qproduct=D*(hliq(tD,xd)-hliq(298.15,xd))
 qbottom=B*(hliq(tB,xb)-hliq(298.15,xb))
 err=Fm-D*xd-B*xb
 energy=qreb+F*hliq(tF,z)-D*hliq(tD,xd)-B*hliq(tB,xb)-qc
 return dict(F_mol=F,D_mol=D,B_mol=B,z=z,xD=xd,xB=xb,alpha=alpha,Nmin=nmin,N=20,
  Rmin=rmin,reflux=reflux,V_mol=V,Tfeed_bubble_K=tF,Tdistillate_K=tD,Tbottom_K=tB,
  methanol_product_mol=D*xd,water_product_mol=D*(1-xd),Qreboiler_J=qreb,Qcondenser_J=qc,
  Qfeed_heater_J=qfeed,Qproduct_cooler_J=qproduct,Qbottom_cooler_J=qbottom,
  component_residual_mol=err,energy_residual_J=energy)

def compress_species(i,pin,pout,eta=.75):
 if pout<=pin:return 0.
 cp=PROPS.HeatCapacityGases[i];dS=R*np.log(pout/pin)/3
 ts=brentq(lambda t:cp.T_dependent_property_integral_over_T(298.15,t)-dS,298.15,1200)
 return 3*cp.T_dependent_property_integral(298.15,ts)/eta
def compression(feed,pbar,scenario,eta):
 pin=[1.]*len(feed)
 if scenario=='H2_30bar_CO2_N2_1bar':pin[1]=30.
 return sum(feed[i]*compress_species(i,pin[i],pbar,eta) for i in range(len(feed)) if feed[i]>0)
def reconstruct(feed,X,Y):
 c,h,m,w,co,n,*extra=np.array(feed,float);x=X/100;y=Y/100
 if not 0<=y<=x<=1:raise ValueError('Y<=X required')
 fm=c*y;fco=c*(x-y)
 f=np.array([c*(1-x),h-3*fm-fco,m+fm,w+fm+fco,co+fco,n,*extra])
 if f.min() < -1e-12:raise ValueError('Negative species flow')
 return np.maximum(f,0)
def pr_flash(F,T,P):
 total=float(sum(F));z=(F/total).tolist();s=FLASH.flash(T=T,P=P,zs=z)
 vf=s.VF
 fv=np.array(s.gas.zs)*total*vf if s.gas is not None else np.zeros(len(F))
 fl=np.array(s.liquid0.zs)*total*(1-vf) if s.liquid0 is not None else np.zeros(len(F))
 residual=float(max(abs(np.array(F)-fv-fl)))
 return s,fl,fv,residual
def evaluate(T,pbar,feed,X,Y,qmol_perkg,scenario='H2_30bar_CO2_N2_1bar',eta=.75,Tcond=298.15):
 feed=np.array(feed,float);F=reconstruct(feed,X,Y)
 atoms=np.array([[1,0,1,0,1,0],[0,2,4,2,0,0],[2,0,1,1,1,0],[0,0,0,0,0,2]],float)
 if len(feed)==8:
  # Extra species exactly He, CH4; methane is a conserved internal tracer.
  atoms=np.c_[atoms,[[0,1],[0,4],[0,0],[0,0]]]
  atoms=np.vstack([atoms,[0,0,0,0,0,0,1,0]])
 atomerr=float(np.max(abs(atoms@F-atoms@feed)))
 s1,l1,v1,e1=pr_flash(F,Tcond,pbar*1e5)
 if sum(l1)<1e-15 or l1[2]<=0:raise ValueError('No methanol liquid after high-pressure flash')
 s2,l2,v2,e2=pr_flash(l1,298.15,101325.)
 if l2[2]<=0:raise ValueError('No methanol liquid after atmospheric flash')
 col=column(float(l2[2]),float(l2[3]))
 product=col['methanol_product_mol']
 scale=(1000/MW[2])/product # per 1 kg contained MeOH (hour for inventory)
 # Conservative mass purity if all residual noncondensables report to product.
 nc=l2.copy();nc[[2,3]]=0
 impurity=float(np.dot(nc,MW))
 purity=product*MW[2]/(product*MW[2]+col['water_product_mol']*MW[3]+impurity)
 work=compression(feed,pbar,scenario,eta)
 zin=(feed/feed.sum()).tolist();zout=(F/F.sum()).tolist()
 hin0=G.to(T=298.15,P=pbar*1e5,zs=zin).H()*sum(feed)
 hinT=G.to(T=T,P=pbar*1e5,zs=zin).H()*sum(feed)
 houtT=G.to(T=T,P=pbar*1e5,zs=zout).H()*sum(F)
 rxn=(houtT+np.dot(F,C.Hfgs))-(hinT+np.dot(feed,C.Hfgs))
 cooling1=houtT-s1.H()*sum(F)
 # Net conditioning after throttling: positive means external heating.
 conditioning2=s2.H()*sum(l1)-s1.liquid0.H()*sum(l1)
 unit=scale/3.6e6
 return dict(product_methanol_mol_per_mol_feed=product,overall_methanol_recovery=product/F[2],
  conservative_product_purity_mass=purity,purity_bound_pass=bool(purity>=.995),
  full_product_validation_pass=False,
  validation_limit='Binary shortcut excludes dissolved-gas column handling and rigorous MESH/column benchmark; no full-product validation claim.',
  compression_kWh_kgMeOH=work*unit,fresh_H2_kg_kgMeOH=feed[1]*MW[1]*scale/1000,
  fresh_CO2_kg_kgMeOH=feed[0]*MW[0]*scale/1000,
  catalyst_kg_for_1kgMeOH_h=(sum(feed)/qmol_perkg)*scale/3600,
  feed_preheat_kWhthermal_kgMeOH=(hinT-hin0)*unit,
  reboiler_kWhthermal_kgMeOH=col['Qreboiler_J']*unit,
  column_feed_heat_kWhthermal_kgMeOH=col['Qfeed_heater_J']*unit,
  reactor_net_heat_kWhthermal_kgMeOH=rxn*unit,
  external_heat_no_integration_kWhthermal_kgMeOH=((hinT-hin0)+col['Qreboiler_J']+col['Qfeed_heater_J']+max(rxn,0)+max(conditioning2,0))*unit,
  primary_cooler_kWhthermal_kgMeOH=cooling1*unit,
  letdown_conditioning_net_kWhthermal_kgMeOH=conditioning2*unit,
  column_condenser_kWhthermal_kgMeOH=col['Qcondenser_J']*unit,
  residual_noncondensables_g_kgMeOH=impurity*scale,
  max_component_residual_mol=max(e1,e2,abs(col['component_residual_mol'])),atom_residual_mol=atomerr,
  **{'column_'+k:v for k,v in col.items()},
  source_feed_mol=feed.tolist(),reactor_out_mol=F.tolist(),HP_gas_mol=v1.tolist(),HP_liquid_mol=l1.tolist(),LP_gas_mol=v2.tolist(),LP_liquid_mol=l2.tolist())
