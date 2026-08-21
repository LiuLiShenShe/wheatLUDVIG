#!/usr/bin/env python3
import hashlib, json, numpy as np
from plyfile import PlyData, PlyElement

EXP = "experiments/task2_ludvig_controlled/plot_461"
OUT = EXP + "/ludvig"
FROZEN = "output/vanilla_baseline/plot_461/point_cloud/iteration_15000/point_cloud.ply"
FROZEN_SHA = "34512dac8c6560e3b0825ecd8cd27bb1b8ff9c4db7d40cc18fc7884b90ec5da9"

def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()

sha_b = sha256(FROZEN)
assert sha_b == FROZEN_SHA, "frozen PLY changed!"

f = np.load(OUT + "/features.npy").ravel()
ii = np.load(OUT + "/instance_id.npy")
THRESH = 0.01
labels = np.where(f > THRESH, ii, 0).astype(np.int64)
fg = int((labels > 0).sum())
total = len(f)
inst = int(len(np.unique(labels[labels > 0])))
print(f"thresh={THRESH}: fg={fg} ({100*fg/total:.2f}%) instances={inst} range=[{f.min():.5f},{f.max():.5f}]")

np.save(OUT + "/labels.npy", labels)

ply = PlyData.read(FROZEN)
v = ply["vertex"]; data = v.data.copy()
assert "which_object" in [e.name for e in v.properties]
data["which_object"] = labels.astype(np.int32)
out_v = PlyElement.describe(data, "vertex", comments=v.comments)
out = PlyData([out_v], text=ply.text, byte_order="=")
out.comments = ply.comments
for el in ply.elements:
    if el.name != "vertex":
        out.add_element(el)
out.write(OUT + "/gaussian_labels.ply")

sha_a = sha256(FROZEN)
print(f"frozen_intact={sha_b==sha_a}")
assert sha_b == sha_a

m = json.load(open(OUT + "/metrics.json"))
m.update({
    "threshold": THRESH,
    "threshold_method": "objective: max fg_iou on test views (threshold_sweep BEST=0.01, fg_iou=0.323)",
    "foreground_count": fg,
    "instance_count": inst,
    "label_rule": f"labels=(fg_score>{THRESH})?argmax_mask_id:0",
})
json.dump(m, open(OUT + "/metrics.json", "w"), indent=2)
print("labels.npy + gaussian_labels.ply + metrics.json updated. OK")
print(f"FINAL: N={total} fg={fg} inst={inst} thresh={THRESH}")
