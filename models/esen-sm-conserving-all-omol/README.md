# esen-sm-conserving-all-omol

Trained by Meta (FAIR Chemistry) on the OMol25 dataset. Unmodified copy from
[facebook/OMol25](https://huggingface.co/facebook/OMol25) on Hugging Face, revision
`86135c8d92d190418a2f2748aa0592f653b5a9e3`. This is the model behind the `esen` surface.

| file | upstream path | what it is |
|---|---|---|
| `esen_sm_conserving_all.pt` | `checkpoints/` | eSEN-sm-conserving weights, trained on the full OMol25 split |
| `iso_atom_elem_refs.yaml` | `references/` | isolated-atom reference energies that fairchem loads with the checkpoint |
| `LICENSE`, `USE_POLICY.md` | `/` | FAIR Chemistry License v1 and its Acceptable Use Policy |

SHA-256 of the checkpoint, equal to the one Hugging Face publishes:

```
01f63da2d071e39fc46a5f22f8369d0fc9de317ab2ef361a76603f5661238025  esen_sm_conserving_all.pt
```

## Loading it from here

```python
from fairchem.core import FAIRChemCalculator
from fairchem.core.units.mlip_unit import load_predict_unit
from omegaconf import OmegaConf

d = "models/esen-sm-conserving-all-omol"
unit = load_predict_unit(f"{d}/esen_sm_conserving_all.pt", inference_settings="single_point",
                         device="cuda", atom_refs=OmegaConf.load(f"{d}/iso_atom_elem_refs.yaml"))
calc = FAIRChemCalculator(unit, task_name="omol")   # set atoms.info["charge"] and ["spin"]
```

Checked with fairchem-core 2.27.0 on CPU, on the first frame of
`data/ts_samples/rxn1_acyclic_26.xyz`: energy identical to loading `esen-sm-conserving-all-omol`
by name from Hugging Face, forces equal to within 4e-7 eV/Å.

`tsfind`'s `esen` surface loads these files (`load_omol25_unit` in `tsfind/surfaces.py`) and falls
back to Hugging Face if they are missing.

## Licence

The weights are under the **FAIR Chemistry License**, not an open-source licence. Anyone who
receives them from this repository is bound by `LICENSE` and `USE_POLICY.md`; redistribution must
stay under the same terms and include a copy of the licence, and publications must acknowledge the
model. The OMol25 dataset itself is CC-BY-4.0.

Citation: Levine et al., *The Open Molecules 2025 (OMol25) Dataset, Evaluations, and Models*,
[arXiv:2505.08762](https://arxiv.org/abs/2505.08762).
