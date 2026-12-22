# Gaussian cross-verification package

> **SUPERSEDED — historical record.** This package is at B3LYP-D3(BJ)/def2-TZVP, the level in
> force when it was exported on 2026-08-18. On 2026-08-25 the vendor confirmed their own level and
> the acceptance standard became **wB97X-D3(BJ)/6-311+G(d,p)**; every object was re-certified there
> on 2026-08-31 and all four barriers moved down by 0.29–0.47 eV. The current geometries and
> expected values are in **`../vendor-level-wb97x/`**. Nothing below has been edited — it is kept
> as the record of what was actually delivered in August.
>
> The three files carrying this notice (`README.md`, `交付說明.md`, `expected_values.json`) were annotated on 2026-09-08 and `CHECKSUMS.sha256` was regenerated to match. The archives `../gaussian-verification.tar.gz` / `.zip` are the
> bytes actually sent in August and keep the original manifest.

Four transition states, their reference geometries, and ready-to-run Gaussian inputs. Everything
here was re-certified from scratch on 2026-08-14 immediately before export.

**Our result, in one line: all four are `n_imaginary = 1`.**

---

## 1. What to expect

| reaction | atoms | imaginary freq | lowest real freqs (cm⁻¹) | barrier vs complex | vs separated reactants |
|---|---|---|---|---|---|
| rxn 4 — acyclic condensation | 26 | **−1062.0** | 24.5, 36.1, 45.2, 50.3, 67.4 | **+1.716 eV** | **+1.405 eV** |
| rxn 5 — four-ring opening | 27 | **−433.9** | 33.5, 44.7, 56.6, 68.2, 98.9 | **+1.084 eV** | **+0.789 eV** |
| rxn 6 — six-ring + HCl elimination | 33 | **−128.8** | 15.4, 21.7, 43.0, 52.9, 57.7 | **+1.117 eV** | **+0.735 eV** |
| rxn 7 — six-ring opening | 33 | **−680.4** | 23.5, 33.2, 52.1, 57.8, 64.3 | **+1.503 eV** | **+1.229 eV** |

Residual forces on the supplied geometries: `fmax` = 0.0038, 0.0021, 0.0023, 0.0010 Ha/Å.

Machine-readable: `expected_values.json`.

**The check that matters is the count, not the value.** A transition state is *defined* by having
exactly one imaginary frequency. The cm⁻¹ values are given so you have a quantitative target, but
see §4 for how far apart they may legitimately land.

---

## 2. What is in each directory

```
<reaction>/
  ts.xyz                              our certified transition state
  reactant_complex.xyz                deepest certified reactant basin (n_imaginary = 0)
  monomer_*.xyz                       lowest certified conformer of each separated reactant

  01_ts_freq.gjf                      frequencies on the geometry AS SUPPLIED — no optimisation
  02_ts_opt_freq.gjf                  re-optimise as a saddle, then frequencies
  03_ts_irc.gjf                       IRC in both directions
  04_reactant_complex_opt_freq.gjf    the barrier's zero
  05/06_monomer_*_opt_freq.gjf        the separated-reactant reference
```

Run `01` first — it is the direct comparison and the cheapest. Run `02` if you want Gaussian to find
its own saddle rather than judge ours; that is the stronger check and should land on the same
structure. `03` confirms the saddle connects reactants to products.

### How many jobs this actually is

**The monomer files are duplicated across directories and are byte-identical.** Each reaction folder
is self-contained so it can be run on its own, but the silanol is the *same* molecule in all four,
and the six-ring substrate is the same in reactions 6 and 7. There are 8 monomer inputs and only
**4 distinct molecules**:

| monomer | appears in | run it |
|---|---|---|
| silanol | all four reactions | **once** |
| acyclic substrate | rxn 4 | once |
| four-ring substrate | rxn 5 | once |
| six-ring substrate | rxn 6 and rxn 7 | **once** |

So the real job counts are:

| scope | jobs |
|---|---|
| **minimum — just confirm each structure is a transition state** | **4** (`01_ts_freq` per reaction) |
| add the references needed to reproduce the barriers | + 4 complexes + 4 distinct monomers = **12** |
| everything, including re-optimisation and IRC | **20** (not the 24 the file count suggests) |

If you only have budget for one thing, run the four `01_ts_freq.gjf`. That is the check the whole
deliverable rests on.

---

## 3. Level of theory — verified compatible, with one deliberate difference

Every route section reads:

```
#p B3LYP/def2TZVP EmpiricalDispersion=GD3BJ Int=UltraFine SCF=Tight
```

| setting | ours | Gaussian | match? |
|---|---|---|---|
| functional | PySCF `b3lyp` → libxc **402** | `B3LYP` | **yes** — libxc 402 is the VWN_RPA (VWN3) form Gaussian implements; PySCF aliases it `B3LYPG`. We did **not** use `b3lyp5` (VWN5), which would have differed by mHartree |
| basis | def2-TZVP | `def2TZVP` | yes (native in G16; G09 needs a basis file) |
| dispersion | D3(BJ) | `EmpiricalDispersion=GD3BJ` | yes |
| grid | gpu4pyscf default | `Int=UltraFine` written explicitly | pinned, not defaulted |
| charge / multiplicity | neutral, closed shell | `0 1` | yes |
| **Coulomb integrals** | **RI / density fitting** | conventional four-centre | **no — deliberate, see below** |

**The one real difference is density fitting.** Our production runs use RI/DF, Gaussian's default
does not. This shifts *absolute* energies (expect the total energy to differ by a few mHartree) and
largely — but not exactly — cancels in a barrier, which is a difference of two energies computed the
same way. If you want to remove this variable entirely, add `DensityFit` to the route section; the
comparison then tests only the codes, not the approximation.

---

## 4. Where the two codes should legitimately disagree

Please read this before treating a mismatch as an error on either side.

**Barriers: expect agreement to a few hundredths of an eV.** Density fitting, grid and integral
thresholds all contribute. A 0.02–0.05 eV difference is normal; 0.2 eV is not, and would be worth
looking into together.

**Imaginary frequency magnitude: expect a few percent, except for reaction 6.** Reaction 6's mode is
**−128.8 cm⁻¹**, an order of magnitude softer than the others. Soft modes are exactly where grid
choice and integral accuracy show up most, so this is the one number likely to differ visibly
between codes. **Its sign — and therefore the verdict — is robust; its magnitude is not.** If
reaction 6 comes back at, say, −90 or −170 cm⁻¹, that is a soft mode being soft, not a disagreement
about whether the structure is a transition state.

**Low real frequencies below ~50 cm⁻¹ are near-free rotors** (methyl and SiCl₃ groups). These are
sensitive to everything and will not match closely. They do not affect the index.

**`01_ts_freq.gjf` runs frequencies at a point that is not exactly stationary in Gaussian's own
coordinates** (residual forces are small but non-zero — see §1). That is fine for counting imaginary
modes, which is the check; if the residual gradient bothers you, use `02` instead, which lets
Gaussian relax to its own saddle first.

---

## 5. Two things to know about the numbers

**Barriers are quoted against two references, and they are not interchangeable.**

* **vs separated reactants** — `E(TS) − E(monomer₁) − E(monomer₂)`. This is our recommended primary
  number: it depends on no complex geometry, is the conventional gas-phase bimolecular reference,
  and can be rebuilt from the reaction SMILES alone.
* **vs the reactant complex** — `E(TS) − E(basin)`. Reported for continuity, but the reactant
  "complex" of two large molecules is a manifold of near-degenerate van der Waals basins (reaction 6
  has three certified within 0.044 eV), so this reference is not uniquely defined at the 0.05 eV
  level. The basin supplied here is the deepest one we certified.

The two differ by exactly that reaction's binding energy: 0.311, 0.295, 0.382, 0.274 eV for
reactions 4, 5, 6, 7.

**Reaction 6 has an open item.** Our own tooling has since found a second certified index-1 saddle
for reaction 6 that appears to connect the same reaction at a barrier **0.035 eV lower**. It is
under adjudication and is *not* included in this package — the geometry supplied here is the one the
currently-delivered number is computed from. If your IRC on reaction 6 lands somewhere unexpected,
that context may be relevant, and we can supply the second geometry on request.

---

## 6. If something disagrees

Useful things to send back, in order:

1. the number of imaginary frequencies and their values;
2. the final SCF energy of each species (so we can separate a barrier disagreement from an
   absolute-energy one);
3. whether `02_ts_opt_freq` moved the geometry, and by how much;
4. where the IRC landed.

The distinction that matters most: **does Gaussian agree the structure is an index-1 saddle**, and
separately, **does it agree on the barrier**. Those can fail independently and have different causes.
