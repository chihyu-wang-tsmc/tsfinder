# Parked: Si2H6 and SiH2Cl2 eliminations — the silylene-plateau wall (joins SiH4)

**Date:** 2026-07-24 · **Level:** B3LYP-D3/def2-TZVP/RI GPU

Both remaining in-house benchmark reactions are parked after bounded attempts, for the same
documented reason SiH4 was parked earlier: **silylene (1,1-)eliminations have near-zero reverse
barriers**, so the TS is an extremely late, narrow ridge on a flat plateau — terrain our
displace-and-minimise IRC and trust-radius refiner cannot resolve.

| reaction | what was measured | why parked |
|---|---|---|
| SiH2Cl2 → SiCl2 + H2 | reaction energy +1.58 eV; reverse barrier **≈ −0.02 eV** (product-side landing). Three attempts: H-H drive (shortcut: angle bend, +4.76 eV artefact), SiHCl3-analogy 3-center guess (slid to products), bounded scan+small-trust refine (path crushes atoms, +234 eV) | TS ridge thinner than our guess accuracy; essentially barrierless reverse |
| Si2H6 → SiH4 + SiH2 | an h-stable index-1 saddle at +2.041 eV — but **below the +2.45 product asymptote**, so it cannot be the dissociation TS. Both IRC directions land on the SAME H-bridged Si2H6 isomer at +1.987 eV (Si–Si 2.84, µ-H). Donor-acceptor SiH4···SiH2 well hypothesis tested and refuted (binding −0.024 eV) | the found saddle belongs to the bridged-isomer plateau, not the target channel; the true dissociation TS has ≈ no reverse barrier |

**The family pattern (now 3 of 3):** SiH4 (strong correlation + plateau), SiH2Cl2 (plateau), Si2H6
(plateau + bridged isomers). Contrast SiHCl3 — the one family member with a substantial reverse
barrier (+0.29 eV) — which resolved cleanly. Selection rule learned: *the reverse barrier, not
system size, predicts difficulty for this toolbox.* The vendor's 26–33-atom condensations, with
reverse barriers of 1.6–3.5 eV, were all easier than these 5–8-atom eliminations.

**What would unpark them:** a real IRC integrator (path-following, not displace-and-minimise);
possibly a reduced-dimension scan of the exit channel. Not worth building for in-house filler
reactions; would be worth it if the vendor's chemistry ever hits a late-TS channel.

Bounded-attempt discipline held: each reaction got a pre-committed number of tries; no
threshold was widened; the parking is documented with the measured evidence.
