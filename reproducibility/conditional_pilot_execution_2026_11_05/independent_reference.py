"""Independent source transcription: six species ODE, all kinetic pressures BAR.

No import of the main reactor module, its kinetics, stoichiometry or EOS.
Nestler parameters are independently converted from Pa to bar. The direct
unexpanded driving-force expressions are used (pilot has positive CO2 and H2).
Species: CO2,H2,MeOH,H2O,CO,N2. Rate units mol/(kgcat s).
"""
import numpy as np
from scipy.integrate import solve_ivp

RGAS=8.31446261815324
RBAR=RGAS/100000

def eq_constants(T,model):
    if model=="VBF1996":
        km=10.0**(3066.0/T-10.592)
        kwgs=10.0**(2073.0/T-2.029)
        return km,1.0/kwgs
    # Graaf2016 source eq8=CO hydrogenation; eq7=RWGS; cycle product gives CO2 route.
    a=np.array([74414.,189.260,.032443,7.0432e-6,-5.6053e-9,1.0344e-12])
    b=np.array([-39412.1,-54.1516,-.055642,2.5760e-5,-7.6594e-9,1.0161e-12])
    kc=np.exp((np.polynomial.polynomial.polyval(T,a)-64.364*T*np.log(T))/(RGAS*T))
    kr=np.exp((np.polynomial.polynomial.polyval(T,b)+18.429*T*np.log(T))/(RGAS*T))
    return kc*kr,kr

class Reference:
    def __init__(self,T,P_Pa,model):
        self.T=T;self.pbar=P_Pa/100000;self.model=model
        self.Km,self.Kr=eq_constants(T,model)
        if model=="VBF1996":
            self.ads_sqrtH=.499*np.exp(17197/(RGAS*T))
            self.ads_water=6.62e-11*np.exp(124119/(RGAS*T))
            self.rM=1.07*np.exp(36696/(RGAS*T))
            self.rR=1.22e10*np.exp(-94765/(RGAS*T))
        elif model=="Nestler2020_SRK":
            # All independently changed from source Pa to bar, including powers.
            self.kmeth=(5.411e-4*1e5)*np.exp(-45458/(RGAS*T))
            self.krwgs=(24.701*np.sqrt(1e5))*np.exp(-54970/(RGAS*T))
            self.ads_CO=(3.321e-18*1e5)*np.exp(109959/(RGAS*T)) # source K1
            self.ads_CO2=8.262e-6*1e5                              # source K2
            self.ads_H2O=(6.430e-14*np.sqrt(1e5))*np.exp(119570/(RGAS*T))
        else:raise ValueError(model)
        Tc=np.array([304.19,33.18,512.64,647.13,132.92,126.2])
        Pc_bar=np.array([73.82,13.13,80.97,220.55,34.99,34.60])
        w=np.array([.228,-.05,.564,.3449,.066,.0377])
        alpha=(1+(.48+1.574*w-.176*w*w)*(1-(T/Tc)**.5))**2
        ai=.42747*RBAR*RBAR*Tc*Tc/Pc_bar*alpha
        self.cross=np.outer(ai**.5,ai**.5)
        self.b=.08664*RBAR*Tc/Pc_bar

    def fugacities_bar(self,y):
        if self.model=="VBF1996":return self.pbar*y
        aa=float(np.sum(self.cross*np.outer(y,y)))
        bb=float(np.dot(self.b,y))
        A=aa*self.pbar/(RBAR*self.T)**2
        B=bb*self.pbar/(RBAR*self.T)
        # Separate polynomial implementation from primary np.roots pathway.
        roots=np.polynomial.polynomial.polyroots([-A*B,A-B-B*B,-1.,1.])
        gas=[z.real for z in roots if abs(z.imag)<1e-9 and z.real>B]
        if not gas:raise ValueError("No gas root")
        Z=max(gas)
        lnphi=self.b/bb*(Z-1)-np.log(Z-B)+(A/B)*(self.b/bb-2*(self.cross@y)/aa)*np.log((Z+B)/Z)
        return self.pbar*y*np.exp(lnphi)

    def rates(self,y):
        c,h,m,water,co,n=self.fugacities_bar(y)
        if c<=0 or h<=0:raise ValueError("Independent direct-form rate requires pilot positive CO2/H2")
        driveM=1-(m*water)/(self.Km*c*h**3)
        driveR=1-(co*water)/(self.Kr*c*h)
        if self.model=="VBF1996":
            ads=1+3453.38*water/h+self.ads_sqrtH*np.sqrt(h)+self.ads_water*water
            return np.array([self.rM*c*h*driveM/ads**3,self.rR*c*driveR/ads])
        ads=(1+self.ads_CO*co+self.ads_CO2*c)*(np.sqrt(h)+self.ads_H2O*water)
        return np.array([self.kmeth*self.ads_CO2*c*h**1.5*driveM/ads,
                         self.krwgs*self.ads_CO2*c*h*driveR/ads])

def solve_independent(T,P_Pa,F_in,W_kg,model):
    f0=np.asarray(F_in,float);fscale=f0.sum();initial=f0/fscale
    tau=W_kg/fscale;ref=Reference(T,P_Pa,model)
    min_stage=0.
    def six_species_rhs(t,z):
        nonlocal min_stage
        min_stage=min(min_stage,float(z.min()))
        if z.min() < -1e-9:raise ValueError("Independent solver negative trial stage")
        stage=np.maximum(z,0)
        rm,rr=ref.rates(stage/stage.sum())
        # Independently written six equations, no main stoichiometry matrix.
        return np.array([-rm-rr,-3*rm-rr,rm,rm+rr,rr,0.])
    rejected=[]
    for divisor in [80,320,1280,5120,20480]:
        min_stage=0.
        try:
            sol=solve_ivp(six_species_rhs,(0,tau),initial,method="Radau",rtol=2e-10,atol=2e-13,
                          first_step=tau/(10000*divisor/80),max_step=tau/divisor)
            break
        except ValueError as exc:
            if str(exc)!="Independent solver negative trial stage":raise
            rejected.append({"step_divisor":divisor,"min_rejected_stage":min_stage})
    else:raise RuntimeError("Independent positive-stage solve did not converge")
    if not sol.success:raise RuntimeError(sol.message)
    if sol.y.min() < -1e-10:raise ValueError("Independent negative accepted flow")
    f=sol.y[:,-1]*fscale
    return {"F":f,"y":f/f.sum(),"min_stage":min_stage,"min_accepted":float(sol.y.min()),
            "rejected":rejected,"steps":len(sol.t),"nfev":sol.nfev}
