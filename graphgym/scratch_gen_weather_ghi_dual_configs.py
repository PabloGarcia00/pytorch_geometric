"""One-off script: generates a GHI (raw irradiance) sibling for each
DUAL-READ weather-on CSI baseline, mirroring scratch_gen_weather_ghi_configs.py
but for the dual-read family (baseline_*_dual[_nomask]-wx=True /
earne_learned_corr_dual-wx=True) rather than the single-read one.

Lesson learned from the single-read version (see paper_extension_notes.md /
session history): cloning from the base TEMPLATE file (configs/pyg/*.yaml)
silently drops any hyperparameter that was only ever set via a CLI opts
override at the original run's launch time, not written into the template
itself -- this bit baseline_linear/svr/knn's *_feature_mode (and svr's
rff_dim/weight_decay), producing an invalid, apples-to-oranges comparison
the first time around. Fixed here by cloning from the CSI run's own fully
-dumped results/.../config.yaml (the actual values used to train it), not
the template -- this captures every CLI-time override automatically.

Only these keys are overridden, everything else (feature_mode, rff_dim,
weight_decay, seq_len, dual_read, mask_physics_impossible, etc.) is copied
verbatim from the real trained CSI config:
  - earne_data.weather_features: clearsky_index_mean -> shortwave_radiation_om_mean
  - earne_data.processed_root / dataset.dir: new _ghi cache dir (processed
    tensor bakes in which weather columns were selected, so GHI needs its
    own cache, can't share CSI's)
  - earne_data.gold_data: forced to the correct 15-min EFS file
    (fleet_gold_layer_15min.parquet) -- the dumped config's own gold_data
    is a stale pre-EFS-migration path that happens to be harmless for CSI
    (its processed cache already exists) but would be a hard dependency
    for a dataset being built fresh, and even if resolved would point at
    the wrong-resolution file (see the single-read version's docstring
    for the full story on why "fleet_gold_layer.parquet" unsuffixed is
    actually 5-min, not 15-min).
  - out_dir: reset to the task-level dir (the dumped value is the
    seed-level dir from a completed run, which would make set_out_dir()
    treat the WHOLE task dir as something to makedirs_rm_exist, not
    append to) -- see configs_gen.py's own out_dir convention.
  - dataset.name: cosmetic.

Usage:
    python scratch_gen_weather_ghi_dual_configs.py
"""
import copy
from pathlib import Path

import yaml

OUT_DIR = Path("configs")

GOLD_DATA = (
    "/mnt/custom-file-systems/efs/fs-0e26e28a2c1df7f40/eda-gold-layer/"
    "fleet_gold_layer_15min.parquet"
)

# model_name (as it appears in results/<model_name>_grid_sweep_weather_only/)
MODELS = [
    "baseline_cvae_dual_nomask",
    "earne_learned_corr_dual",
    "baseline_lstm_dual_nomask",
    "baseline_mlp_dual_nomask",
    "baseline_linear_dual",
    "baseline_svr_dual",
    "baseline_knn_dual",
]

written = []
for model in MODELS:
    csi_cfg_path = Path(
        f"results/{model}_grid_sweep_weather_only/{model}-wx=True/config.yaml"
    )
    cfg = yaml.safe_load(csi_cfg_path.read_text())

    features = cfg["earne_data"]["weather_features"]
    if "clearsky_index_mean" not in features:
        raise ValueError(
            f"{csi_cfg_path}: expected 'clearsky_index_mean' in weather_features, "
            f"got {features}"
        )
    cfg["earne_data"]["weather_features"] = [
        "shortwave_radiation_om_mean" if f == "clearsky_index_mean" else f
        for f in features
    ]

    old_root = cfg["earne_data"]["processed_root"]
    new_root = old_root.replace("_csi", "_ghi")
    assert new_root != old_root, f"{csi_cfg_path}: processed_root {old_root!r} has no '_csi'"
    cfg["earne_data"]["processed_root"] = new_root
    cfg.setdefault("dataset", {})["dir"] = new_root
    cfg["earne_data"]["gold_data"] = GOLD_DATA

    ghi_name = f"{model}_ghi"
    cfg["dataset"]["name"] = f"earne_{ghi_name}"

    task_dir = f"results/{ghi_name}_grid_sweep_weather_only"
    cfg["out_dir"] = task_dir
    # The CSI source is a POST-training dump, which has run_dir added by
    # set_run_dir() during that earlier training run -- not a declared
    # schema key, so a fresh main.py's strict (non-set_new_allowed)
    # load_cfg()/merge_from_file() rejects it with
    # "KeyError: Non-existent config key: run_dir". set_run_dir() recomputes
    # it fresh on the next launch anyway, so it's safe to just drop here.
    cfg.pop("run_dir", None)

    out_path = OUT_DIR / f"{ghi_name}_grid_sweep_weather_only" / f"{ghi_name}-wx=True.yaml"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(yaml.dump(cfg, sort_keys=False, default_flow_style=False))
    written.append(str(out_path))

print(f"wrote {len(written)} configs")
for p in written:
    print(" ", p)
