from __future__ import annotations
from dataclasses import dataclass
import yaml

_HYBRIDS = ("b3lyp", "wb97x", "wb97m", "pbe0")


def _is_hybrid(functional: str) -> bool:
    return any(functional.lower().startswith(h) for h in _HYBRIDS)


@dataclass
class RunConfig:
    ladders: dict[str, list[int]]
    functionals: list[str]
    bases: list[str]
    df_options: list[bool]
    engine: str
    basis_spot_check: dict[str, list[int]] | None
    thresholds: dict[str, float]


def load_config(path) -> RunConfig:
    with open(path) as fh:
        raw = yaml.safe_load(fh)
    return RunConfig(
        ladders={k: list(v) for k, v in raw["ladders"].items()},
        functionals=list(raw["functionals"]),
        bases=list(raw["bases"]),
        df_options=list(raw.get("df_options", [False])),
        engine=raw.get("engine", "cpu"),
        basis_spot_check=raw.get("basis_spot_check"),
        thresholds=raw.get("thresholds", {"b_exponent": 2.7}),
    )


def expand_matrix(cfg: RunConfig) -> list[dict]:
    jobs: list[dict] = []
    for ladder, sizes in cfg.ladders.items():
        for size in sizes:
            for basis in cfg.bases:
                if cfg.basis_spot_check and basis in cfg.basis_spot_check:
                    if size not in cfg.basis_spot_check[basis]:
                        continue
                for functional in cfg.functionals:
                    df_opts = cfg.df_options if _is_hybrid(functional) else [False]
                    for df_on in sorted(set(df_opts)):
                        jobs.append({
                            "ladder": ladder, "size": size, "functional": functional,
                            "basis": basis, "df_on": bool(df_on),
                        })
    return jobs
