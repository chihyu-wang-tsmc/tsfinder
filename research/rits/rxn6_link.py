"""Bounded check: does rxn6-s4's rev-side intermediate (+0.846) connect to the reactant complex
below the s4 saddle (+0.892)? Single-point scan, safety-gated. If yes, rxn6's barrier revises to
~+0.89; if the path spikes or is unsafe, +1.331 stands with the indication documented."""
import numpy as np, time
from ts_finder.method.config import MethodConfig
from ts_finder.method.backends import get_backend
from atomistic_foundation.saddle.dft_pes import CachedDFTPES

if __name__=="__main__":
    t0=time.time(); EV=27.2114
    ep=np.load("/home/mcc/tsml-tsmc/.scratch/rxn6/endpoints.npz",allow_pickle=True)
    syms=tuple(ep["syms"].tolist()); e_react=float(ep["e_react"])
    x_r=ep["x_react"]
    # re-derive the rev landing from the champion run deterministically? It wasn't saved — redo the
    # displacement+minimise quickly is 33-atom... instead reuse audit npz saddle and redo rev IRC?
    # Cheaper: the champions script minimised from x - step*v; reproduce identically.
    from ts_finder.method.parallel import make_gradient_map
    from atomistic_foundation.saddle.minimize import fire_minimize
    from atomistic_foundation.saddle.refine import _projected_modes
    from atomistic_foundation.saddle.verify import _fd_hessian
    d=np.load("/home/mcc/tsml-tsmc/.scratch/rits/audit_rxn_ring6_elim_33_s4.npz",allow_pickle=True)
    x=d["x"]
    cfg=MethodConfig(functional="b3lyp",basis="def2-tzvp",df=True,disp="d3bj")
    pes=CachedDFTPES(syms,cfg,get_backend("gpu"),max_cache=16384)
    gmap=make_gradient_map(syms,cfg,"gpu",workers=2)
    H=_fd_hessian(pes,x,0.01,gradient_map=gmap)
    lam,V,Q=_projected_modes(H,x)
    v=Q@V[:,0]; v/=np.linalg.norm(v)
    step=0.25/float(np.max(np.linalg.norm(v.reshape(-1,3),axis=1)))
    r=fire_minimize(pes,x-step*v,fmax_tol=0.01,max_iter=400)
    x_int=r.x
    e_int=(float(pes.energy(x_int))-e_react)*EV
    print(f"intermediate re-derived: {e_int:+.3f} eV ({time.time()-t0:.0f}s)",flush=True)
    # safety + scan
    worst=1e9
    for f in np.linspace(0,1,21):
        p=((1-f)*x_r+f*x_int).reshape(-1,3)
        dm=np.linalg.norm(p[:,None]-p[None,:],axis=-1); np.fill_diagonal(dm,np.inf)
        worst=min(worst,float(dm.min()))
    print(f"linear-path min pair distance: {worst:.2f} A",flush=True)
    if worst<0.8:
        print("UNSAFE linear path -> cannot resolve cheaply; +1.331 stands, indication documented",
              flush=True)
    else:
        es=[]
        for f in np.linspace(0,1,21):
            e=(float(pes.energy((1-f)*x_r+f*x_int))-e_react)*EV
            es.append(e)
        es=np.array(es)
        print(f"path max: {es.max():+.3f} eV at t={np.argmax(es)/20:.2f} "
              f"(s4 saddle: +0.892)",flush=True)
        if es.max()<0.95:
            print("VERDICT: channel CONFIRMED below +0.95 -> rxn6 barrier revises to ~+0.892",flush=True)
        else:
            print(f"VERDICT: path spikes to {es.max():+.2f} (upper bound; a barrier may exist "
                  f"between complex and intermediate) -> UNRESOLVED, +1.331 stands with indication",
                  flush=True)
    print(f"DONE {time.time()-t0:.0f}s",flush=True)
