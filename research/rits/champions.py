"""Champion verification: IRC + h-sweep for the audit's revision candidates.
Pre-registered: rxn6's two champions (modes -0.012/-0.045, an order softer than the published
channel's -0.126) are predicted to FAIL connectivity — conformer-rearrangement saddles, not the
H-transfer TS. If both fail, rxn6's published +1.331 stands (audited)."""
import numpy as np, time
from ts_finder.method.config import MethodConfig
from ts_finder.method.backends import get_backend
from ts_finder.method.parallel import make_gradient_map
from atomistic_foundation.saddle.dft_pes import CachedDFTPES
from atomistic_foundation.saddle.minimize import fire_minimize
from atomistic_foundation.saddle.refine import _projected_modes
from atomistic_foundation.saddle.verify import _fd_hessian

CHAMPS=[  # key, sample, endpoints npz, core pairs (b1,b2,f1,f2), workers
    ("rxn5_ring4_open_27",2,"/home/mcc/tsml-tsmc/.scratch/rxn5/endpoints.npz",
     [(9,14),(1,6),(9,6),(1,14)],4),
    ("rxn_ring6_elim_33",0,"/home/mcc/tsml-tsmc/.scratch/rxn6/endpoints.npz",
     [(5,27),(6,17),(5,6),(27,17)],2),
    ("rxn_ring6_elim_33",4,"/home/mcc/tsml-tsmc/.scratch/rxn6/endpoints.npz",
     [(5,27),(6,17),(5,6),(27,17)],2),
    ("rxn_ring_open_33",0,"/home/mcc/tsml-tsmc/.scratch/rxn7v/endpoints.npz",
     [(13,18),(1,10),(13,10),(1,18)],2),
]

if __name__=="__main__":
    t0=time.time(); EV=27.2114
    cfg=MethodConfig(functional="b3lyp",basis="def2-tzvp",df=True,disp="d3bj")
    be=get_backend("gpu")
    for key,si,ep_path,pairs,workers in CHAMPS:
        d=np.load(f"/home/mcc/tsml-tsmc/.scratch/rits/audit_{key}_s{si}.npz",allow_pickle=True)
        ep=np.load(ep_path,allow_pickle=True)
        syms=tuple(ep["syms"].tolist()); e_react=float(ep["e_react"])
        x=d["x"]; bar=float(d["bar"])
        pes=CachedDFTPES(syms,cfg,be,max_cache=16384)
        gmap=make_gradient_map(syms,cfg,"gpu",workers=workers)
        print(f"\n=== {key} s{si} ({bar:+.3f} eV) ===",flush=True)
        counts={}
        for h in (0.005,0.02,0.04):
            H=_fd_hessian(pes,x,h,gradient_map=gmap)
            lam,_,_=_projected_modes(H,x)
            counts[h]=int((lam<-1e-3).sum())
        print(f"h-sweep n_neg: {counts}",flush=True)
        H=_fd_hessian(pes,x,0.01,gradient_map=gmap)
        lam,V,Q=_projected_modes(H,x)
        v=Q@V[:,0]; v/=np.linalg.norm(v)
        step=0.25/float(np.max(np.linalg.norm(v.reshape(-1,3),axis=1)))
        lands=[]
        for sign,tag in ((+1,"fwd"),(-1,"rev")):
            r=fire_minimize(pes,x+sign*step*v,fmax_tol=0.01,max_iter=400)
            p=r.x.reshape(-1,3)
            core=[round(float(np.linalg.norm(p[a-1]-p[b-1])),2) for a,b in pairs]
            e=(float(pes.energy(r.x))-e_react)*EV
            lands.append((core,e))
            print(f"IRC {tag}: dE={e:+.3f} eV core(b1,b2,f1,f2)={core}",flush=True)
        # reaction happened iff one side has forming bonds MADE (f1<2.2) and other side INTACT
        made=[l for l in lands if l[0][2]<2.2 and l[0][3]<1.6]
        intact=[l for l in lands if l[0][3]>2.0 or l[0][2]>2.5]
        verdict="CONNECTS the reaction" if (made and intact) else "NOT the reaction TS (conformer saddle)"
        print(f"VERDICT: {verdict} ({time.time()-t0:.0f}s)",flush=True)
    print(f"\nCHAMPIONS DONE {time.time()-t0:.0f}s",flush=True)
