"""Zip-local vs national leave-one-out reference for Sundael's RUN B.

scratch_sundael_transfer.py's RUN B pools export + theoretical-generation
across the WHOLE fleet (minus self) to build its "independent" PV ratio
reference (see its lines 261-274 for why: most 2-digit-zip groups are too
sparse for a per-zip pool to be anything but self-referential). This script
answers the follow-up question directly: for the handful of zip groups that
ARE populous enough (>=2 "seen" members), does pooling the leave-one-out
reference WITHIN the zip group instead of across the whole fleet change
Sundael's accuracy?

This is a genuinely different experiment from the standard sundael_transfer
run -- same raw data and same clear-sky basis (RUN A), but a non-standard
reference-pooling scope Sundael wasn't originally calibrated around. Its
predictions are scored separately (see sundael_zip_loo_metrics.py) and
written into the metrics tables under a distinct sweep name so they're never
confused with the regular fleet-wide sundael_transfer numbers.

Produces ONLY the "seen" population's zip-local-pooled prediction parquet
(held-out population intentionally out of scope). Needs the SAME env as
scratch_sundael_transfer.py:

    SUNDAEL_GOLD=... SUNDAEL_COORDS=... SUNDAEL_OUT=results/sundael_zip_loo_compare \
    .conda-sundael/bin/python scratch_sundael_zip_loo_compare.py
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent / "third_party"))
from sundael import PVConfig, PVDisaggregator  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from scratch_sundael_transfer import (  # noqa: E402 -- reuse, don't duplicate
    build_inputs,
    load_pivots,
    log,
    ones_reference,
)

OUT = Path(os.environ.get("SUNDAEL_OUT", str(Path(__file__).resolve().parent / "results" / "sundael_zip_loo_compare")))
OUT.mkdir(parents=True, exist_ok=True)


def main():
    population = "seen"
    D = load_pivots(population=population)
    net_con, net_gen, area_mapping, area_latlon, areas, temperature = build_inputs(D)
    areas = list(area_latlon.index)
    keep_users = [u for u in net_con.index if area_mapping[u] in set(areas)]
    net_con, net_gen = net_con.loc[keep_users], net_gen.loc[keep_users]
    area_mapping = {u: area_mapping[u] for u in keep_users}
    D["ids"] = keep_users
    log(f"[{population}] final run set: {len(keep_users)} users")

    config = PVConfig(auto_infer_temp=False)

    # ---- RUN A: clear-sky reference (shared basis, identical to the national run) ----
    log(f"[{population}] RUN A: clear-sky reference (shared basis)")
    pvA = PVDisaggregator(
        pv_ratio=ones_reference(areas, D["ts"]),
        area_mapping=area_mapping,
        area_latlon=area_latlon,
        temperature=temperature,
        config=config,
    )
    resA = pvA.disaggregate(net_con, net_gen, use_sampling=True)
    genA = resA["generation"]

    # ---- RUN B: fleet-wide (national) leave-one-out reference ----
    # Identical logic to scratch_sundael_transfer.py's RUN B, recomputed here
    # (rather than reusing its saved pred_generation_ref.parquet) so both the
    # national and zip-local scopes are scored against the SAME gold-layer
    # snapshot and timestamp grid -- the fleet has drifted since that run was
    # produced (one more full-span user today, 63 vs 62), and reusing the
    # stale parquet against today's rebuilt val+test window produced mostly
    # non-overlapping timestamps when cross-checked.
    log(f"[{population}] RUN B: fleet-wide (national) leave-one-out reference")
    n_users = len(keep_users)
    sum_export_nat = net_gen.loc[keep_users].sum(axis=0)
    sum_theo_nat = genA.loc[keep_users].sum(axis=0)
    ref_rows_nat = {}
    for u in keep_users:
        loo_export = (sum_export_nat - net_gen.loc[u]) / (n_users - 1)
        loo_theo = (sum_theo_nat - genA.loc[u]) / (n_users - 1)
        ratio = (loo_export / loo_theo.replace(0, np.nan)).clip(0, 1).fillna(0)
        ref_rows_nat[u] = ratio.values
    pv_ratio_nat = pd.DataFrame(ref_rows_nat, index=D["ts"]).T

    area_mapping_nat = {u: u for u in keep_users}
    area_latlon_nat = pd.DataFrame(
        {
            "latitude": [area_latlon.loc[area_mapping[u], "latitude"] for u in keep_users],
            "longitude": [area_latlon.loc[area_mapping[u], "longitude"] for u in keep_users],
        },
        index=keep_users,
    )
    pv_nat = PVDisaggregator(
        pv_ratio=pv_ratio_nat,
        area_mapping=area_mapping_nat,
        area_latlon=area_latlon_nat,
        temperature=temperature,
        config=config,
    )
    res_nat = pv_nat.disaggregate(net_con, net_gen, use_sampling=True)
    res_nat["generation"].to_parquet(OUT / "pred_generation_national.parquet")
    log(f"done. {len(keep_users)} users scored under national LOO, "
        f"saved to {OUT / 'pred_generation_national.parquet'}")

    # ---- RUN B': ZIP-LOCAL leave-one-out reference ----
    # Same construction as scratch_sundael_transfer.py's RUN B, but the pool
    # for each user is restricted to OTHER users sharing the same 2-digit-zip
    # "area", instead of the whole fleet. Users whose zip group has <2
    # members (no one to pool with) get NaN -- can't do leave-one-out at all.
    by_area = {}
    for u, a in area_mapping.items():
        by_area.setdefault(a, []).append(u)

    log(f"[{population}] RUN B': zip-local leave-one-out reference "
        f"({sum(1 for g in by_area.values() if len(g) >= 2)} zip groups with >=2 members)")
    ref_rows = {}
    pool_sizes = {}
    for u in keep_users:
        peers = [v for v in by_area[area_mapping[u]] if v != u]
        pool_sizes[u] = len(peers)
        if len(peers) == 0:
            ref_rows[u] = np.full(len(D["ts"]), np.nan)
            continue
        sum_export = net_gen.loc[peers].sum(axis=0)
        sum_theo = genA.loc[peers].sum(axis=0)
        ratio = (sum_export / sum_theo.replace(0, np.nan)).clip(0, 1).fillna(0)
        ref_rows[u] = ratio.values
    pv_ratioB = pd.DataFrame(ref_rows, index=D["ts"]).T  # [users x ts]

    # log pool sizes for the zip groups this follow-up cares about, so the
    # run log itself documents what each zip's local pool actually was
    zips_of_interest = {"49": [], "68": [], "26": []}
    for u, z in area_mapping.items():
        if z in zips_of_interest:
            zips_of_interest[z].append(u)
    for z, users in zips_of_interest.items():
        if users:
            sizes = {u: pool_sizes[u] for u in users}
            log(f"  zip {z}: users={sorted(users)} local pool sizes={sizes}")

    area_mapping_B = {u: u for u in keep_users}
    area_latlon_B = pd.DataFrame(
        {
            "latitude": [area_latlon.loc[area_mapping[u], "latitude"] for u in keep_users],
            "longitude": [area_latlon.loc[area_mapping[u], "longitude"] for u in keep_users],
        },
        index=keep_users,
    )

    # users with no peers (NaN ratio row) can't be disaggregated meaningfully
    # under this scope -- drop them from this run rather than feed NaN in.
    computable = [u for u in keep_users if pool_sizes[u] > 0]
    dropped = [u for u in keep_users if pool_sizes[u] == 0]
    if dropped:
        log(f"[{population}] dropping {len(dropped)} users with a singleton zip "
            f"(no local peers, zip-local LOO undefined): {dropped}")

    pvB = PVDisaggregator(
        pv_ratio=pv_ratioB.loc[computable],
        area_mapping={u: area_mapping_B[u] for u in computable},
        area_latlon=area_latlon_B.loc[computable],
        temperature=temperature,
        config=config,
    )
    resB = pvB.disaggregate(net_con.loc[computable], net_gen.loc[computable], use_sampling=True)
    resB["generation"].to_parquet(OUT / "pred_generation_ziplocal.parquet")
    log(f"done. {len(computable)} users scored under zip-local LOO, "
        f"saved to {OUT / 'pred_generation_ziplocal.parquet'}")


if __name__ == "__main__":
    main()
