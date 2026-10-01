"""Recover raw Smartmeter-ID -> gold-layer user_id by matching 5-min consumption
series (candidates restricted to the same 2-digit zipcode/Regiocode).
Writes notebooks/device_to_user_id.csv."""
import sys, time
import pandas as pd
from onemin_stream_adapter import GOLD_LAYER_5MIN, META_DATA_PATH, load_real_oneminute

gold = pd.read_parquet(GOLD_LAYER_5MIN, columns=["timestamp", "user_id", "zipcode", "consumption_w"])
meta = pd.read_csv(META_DATA_PATH, sep="\t")
if len(sys.argv) > 1:
    meta = meta.head(int(sys.argv[1]))
zip_users = gold.groupby("zipcode")["user_id"].unique().to_dict()
all_users = gold["user_id"].unique()
rows = []
for _, m in meta.iterrows():
    dev, zc = m["Smartmeter-ID"], m["Regiocode"]
    t0 = time.time()
    try:
        d = load_real_oneminute(dev, 5)[["timestamp", "consumption_w"]]
    except Exception as e:
        rows.append(dict(device_id=dev, solar_id=m["Solar-ID"], zipcode=zc, user_id=None, match_frac=0, n_overlap=0, note=f"ingest fail: {e}"))
        continue
    best = (None, 0.0, 0)
    cands = list(zip_users.get(f"{float(zc)}", [])) or list(all_users)
    for u in cands:
        g = gold[gold.user_id == u][["timestamp", "consumption_w"]]
        j = d.merge(g, on="timestamp", suffixes=("_raw", "_gold")).dropna()
        if len(j) < 100:
            continue
        frac = ((j.consumption_w_raw - j.consumption_w_gold).abs() < 1.0).mean()
        if frac > best[1]:
            best = (u, frac, len(j))
    rows.append(dict(device_id=dev, solar_id=m["Solar-ID"], zipcode=zc, user_id=best[0], match_frac=best[1], n_overlap=best[2], note=""))
    print(dev, zc, best, f"{time.time()-t0:.1f}s", flush=True)
pd.DataFrame(rows).to_csv("device_to_user_id.csv", index=False)
