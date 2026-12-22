"""Conformer-ensemble audit for rxns 5/6/7v: refine + classify all five RitS samples per reaction,
compare the certified ensemble against the published barrier. rxn4's audit corrected its barrier by
-0.47 eV; these three are owed the same scrutiny. Durable per-sample checkpoints."""
import os, numpy as np, time
from ts_finder.method.config import MethodConfig
from ts_finder.method.backends import get_backend
from ts_finder.method.parallel import make_gradient_map
from atomistic_foundation.saddle.dft_pes import CachedDFTPES
from atomistic_foundation.saddle.refine import refine_saddle
from atomistic_foundation.saddle.verify import classify_stationary_point

CASES=[  # key, endpoints npz, published barrier (eV), workers
    ("rxn5_ring4_open_27","/home/mcc/tsml-tsmc/.scratch/rxn5/endpoints.npz",1.208,4),
    ("rxn_ring6_elim_33","/home/mcc/tsml-tsmc/.scratch/rxn6/endpoints.npz",1.331,2),
    ("rxn_ring_open_33","/home/mcc/tsml-tsmc/.scratch/rxn7v/endpoints.npz",1.617,2),
]

def read_xyz(path):
    frames=[]; lines=[l.rstrip("\n") for l in open(path)]; i=0
    while i<len(lines):
        if not lines[i].strip(): i+=1; continue
        n=int(lines[i].split()[0])
        frames.append(np.array([[float(v)for v in b.split()[1:4]]for b in lines[i+2:i+2+n]]))
        i+=2+n
    return frames

if __name__=="__main__":
    t0=time.time(); EV=27.2114
    cfg=MethodConfig(functional="b3lyp",basis="def2-tzvp",df=True,disp="d3bj")
    be=get_backend("gpu")
    for key,ep_path,pub,workers in CASES:
        ep=np.load(ep_path,allow_pickle=True)
        syms=tuple(ep["syms"].tolist()); e_react=float(ep["e_react"])
        frames=read_xyz(f"/home/mcc/tsml-tsmc/.scratch/rits/out_{key}.xyz")
        pes=CachedDFTPES(syms,cfg,be,max_cache=16384)
        gmap=make_gradient_map(syms,cfg,"gpu",workers=workers)
        print(f"\n=== {key} (published {pub:+.3f} eV) ===",flush=True)
        best=None
        for si,f in enumerate(frames):
            ck=f"/home/mcc/tsml-tsmc/.scratch/rits/audit_{key}_s{si}.npz"
            if os.path.exists(ck):
                d=np.load(ck,allow_pickle=True)
                bar=float(d["bar"]); nn=int(d["n_neg"])
                print(f"s{si}: {bar:+.3f} eV n_neg={nn} (checkpoint)",flush=True)
            else:
                res=refine_saddle(pes,f.reshape(-1),fmax_tol=0.005,max_steps=15,
                                  hessian_recompute=5,gradient_map=gmap)
                if not res.converged:
                    print(f"s{si}: NOT CONVERGED",flush=True)
                    np.savez(ck,bar=99.0,n_neg=-1); continue
                sp=classify_stationary_point(pes,res.x,gradient_map=gmap)
                bar=(res.energy-e_react)*EV; nn=sp.n_negative
                np.savez(ck,x=res.x,e=res.energy,bar=bar,n_neg=nn,vib=sp.vib_eigenvalues)
                print(f"s{si}: {bar:+.3f} eV n_neg={nn} lowest "
                      f"{np.round(sp.vib_eigenvalues[:3],5)} ({time.time()-t0:.0f}s)",flush=True)
            if nn==1 and (best is None or bar<best): best=bar
        if best is not None:
            print(f"{key}: lowest certified {best:+.3f} vs published {pub:+.3f} "
                  f"({'REVISION NEEDED' if best<pub-0.05 else 'published stands'})",flush=True)
    print(f"\nAUDIT DONE {time.time()-t0:.0f}s",flush=True)
