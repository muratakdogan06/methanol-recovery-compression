"""Unfitted reference kinetics and mass-coordinate isothermal PFR.

Species [CO2,H2,CH3OH,H2O,CO,N2]; r=[CO2->MeOH, RWGS].
Rates mol/(kgcat s), flows mol/s, W kgcat, T K, P absolute Pa.
No outcome-dependent fitted constants, no epsilon feed, no endpoint clipping.
"""
import numpy as np
from scipy.integrate import solve_ivp

R = 8.31446261815324
SPECIES = ["CO2", "H2", "CH3OH", "H2O", "CO", "N2"]
NU = np.array([[-1,-1],[-3,-1],[1,0],[1,1],[0,1],[0,0]],float)
ATOMS = np.array([[1,0,1,0,1,0],[0,2,4,2,0,0],[2,0,1,1,1,0],[0,0,0,0,0,2]],float)
TC = np.array([304.19,33.18,512.64,647.13,132.92,126.2])
PC = np.array([73.82,13.13,80.97,220.55,34.99,34.60])*1e5
OMEGA = np.array([.228,-.05,.564,.3449,.066,.0377])

def equilibrium(T, model):
    """Return K_M [bar^-2], K_RWGS [dimensionless]."""
    if model == "VBF1996":
        return 10**(3066/T-10.592), 10**(-2073/T+2.029)
    if model != "Nestler2020_SRK":
        raise ValueError(model)
    # Graaf & Winkelman 2016 Eq8 gives CO+2H2->MeOH, NOT CO2 route.
    a = [7.44140e4,1.89260e2,3.2443e-2,7.0432e-6,-5.6053e-9,1.0344e-12,-6.4364e1]
    b = [-3.94121e4,-5.41516e1,-5.5642e-2,2.5760e-5,-7.6594e-9,1.0161e-12,1.8429e1]
    def K(c):
        return np.exp((sum(c[i]*T**i for i in range(6))+c[6]*T*np.log(T))/(R*T))
    kc, kr = K(a), K(b)
    return kc*kr, kr

class Kinetics:
    def __init__(self, T, P, model):
        self.T,self.P,self.model = T,P,model
        self.km_eq,self.kr_eq = equilibrium(T,model)
        if model == "VBF1996":
            self.ch = .499*np.exp(17197/(R*T))
            self.ca = 6.62e-11*np.exp(124119/(R*T))
            self.km = 1.07*np.exp(36696/(R*T))
            self.kr = 1.22e10*np.exp(-94765/(R*T))
        else:
            self.k1 = 5.411e-4*np.exp(-45458/(R*T))
            self.k2 = 24.701*np.exp(-54970/(R*T))
            self.K1 = 3.321e-18*np.exp(109959/(R*T))
            self.K2 = 8.262e-6
            self.K3 = 6.430e-14*np.exp(119570/(R*T))
        m = .480+1.574*OMEGA-.176*OMEGA**2
        alpha = (1+m*(1-np.sqrt(T/TC)))**2
        ai = .42747*R**2*TC**2/PC*alpha
        self.aij = np.sqrt(np.outer(ai,ai))  # kij=0, explicit assumption
        self.bi = .08664*R*TC/PC

    def srk(self,y):
        am = y@self.aij@y
        bm = y@self.bi
        A = am*self.P/(R*self.T)**2
        B = bm*self.P/(R*self.T)
        roots = np.roots([1,-1,A-B-B**2,-A*B])
        valid = roots.real[(abs(roots.imag)<1e-9)&(roots.real>B)]
        if not len(valid):
            raise ValueError("No physical gas root")
        Z = max(valid)
        logphi = (self.bi/bm)*(Z-1)-np.log(Z-B) - (A/B)*(2*(self.aij@y)/am-self.bi/bm)*np.log1p(B/Z)
        return np.exp(logphi),Z

    def driving(self,y):
        """Ratios in consistent pressure units; for sign/equilibrium QA."""
        if self.model == "VBF1996":
            p=y*self.P/1e5
        else:
            p=y*self.P*self.srk(y)[0]/1e5
        c,h,m,w,co,n=p
        return np.array([m*w/(c*h**3*self.km_eq),co*w/(c*h*self.kr_eq)])

    def rates(self,y):
        if self.model == "VBF1996":
            c,h,m,w,co,n = y*(self.P/1e5)
            if h<=0:
                raise ValueError("Model domain requires positive H2; no epsilon substitute")
            D=1+3453.38*w/h+self.ch*np.sqrt(h)+self.ca*w
            # Algebraically remove division by CO2; correct at exact zero CO2.
            return np.array([self.km*(c*h-w*m/(self.km_eq*h*h))/D**3,
                             self.kr*(c-w*co/(self.kr_eq*h))/D])
        c,h,m,w,co,n = y*self.P*self.srk(y)[0]
        if h<=0:
            raise ValueError("Model domain requires positive H2")
        # Source Eq8/9 and nomenclature: K1 binds CO, K2 binds CO2.
        D=(1+self.K1*co+self.K2*c)*(np.sqrt(h)+self.K3*w)
        KM_Pa=self.km_eq/1e10
        return np.array([self.k1*self.K2*(c*h**1.5-m*w/(KM_Pa*h**1.5))/D,
                         self.k2*self.K2*(c*h-co*w/self.kr_eq)/D])

def integrate(T,P,F0,W,model,method="DOP853",rtol=1e-9,atol=1e-12,profile=False):
    F0=np.array(F0,float)
    ft=F0.sum()
    if W<0 or (F0<0).any() or ft<=0 or T<=0 or P<=0:
        raise ValueError("Invalid physical input")
    z0=F0/ft
    kin=Kinetics(T,P,model)
    tau=W/ft
    min_stage=0.0
    def rhs(t,x):
        nonlocal min_stage
        z=z0+NU@x
        min_stage=min(min_stage,float(z.min()))
        if z.min() < -1e-9:
            raise ValueError(f"Negative solver stage {z.min()}; reduce step, do not clip output")
        # Roundoff-only stage treatment, counted; endpoint is NEVER clipped.
        z=np.maximum(z,0)
        return kin.rates(z/z.sum())
    def jac(t,x):
        # Fixed tiny directional perturbation prevents default Radau Jacobian
        # probes from fabricating macroscopic negative product flows at inlet.
        step=1e-12
        v=rhs(t,x)
        return np.column_stack([(rhs(t,x+np.eye(2)[j]*step)-v)/step for j in range(2)])
    retries=[]
    if tau==0:
        ts=np.array([0.]); xs=np.zeros((2,1)); nfev=0
    else:
        kw={"jac":jac} if method=="Radau" else {}
        # A trial stage outside the physical simplex is REJECTED. Restart with
        # smaller steps, retaining the original tolerances and all inlet zeros.
        # This is numerical refinement, not clipping a negative solution.
        for divisor in [40,160,640,2560,10240,40960]:
            min_stage=0.0
            try:
                sol=solve_ivp(rhs,(0,tau),[0.,0.],method=method,rtol=rtol,atol=atol,
                              first_step=tau/(10000*divisor/40),max_step=tau/divisor,
                              dense_output=profile,**kw)
                break
            except ValueError as exc:
                if "Negative solver stage" not in str(exc):
                    raise
                retries.append({"step_divisor":divisor,"rejected_stage_min":min_stage})
        else:
            raise RuntimeError(f"Positive-stage integration failed after refinements: {retries}")
        if not sol.success:
            raise RuntimeError(sol.message)
        ts=sol.t;xs=sol.y;nfev=sol.nfev
        if profile:
            ts=np.linspace(0,tau,201);xs=sol.sol(ts)
    z=z0[:,None]+NU@xs
    if z.min() < -1e-10:
        raise ValueError("Negative trajectory/endpoint")
    F=ft*z[:,-1]
    y=F/F.sum()
    closure=np.max(abs(ATOMS@F-ATOMS@F0))/max(abs(ATOMS@F0))
    out={"F":F,"y":y,"extent_mol_s":ft*xs[:,-1],"atom_relative_error":float(closure),
         "min_stage_normalized_flow":min_stage,"min_trajectory_normalized_flow":float(z.min()),"nfev":nfev,
         "rejected_trial_restarts":retries}
    if profile:
        out.update({"profile_W":ts*ft,"profile_F":ft*z,"profile_y":z/z.sum(axis=0)})
    return out
