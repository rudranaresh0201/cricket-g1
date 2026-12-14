"""Widen a trained tracking checkpoint so it accepts extra observation columns (appended at the end).
New input weights are ZERO, so the policy behaves exactly as before until training learns to use them.
usage: python convert_ckpt.py in.pt out.pt <extra_actor_cols> <extra_critic_cols> [normalizer sample count]"""
import sys, torch
src, dst, ea, ec = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
c = torch.load(src, map_location="cpu", weights_only=False)

def widen(sd, extra):
    w = sd["mlp.0.weight"]; old = w.shape[1]
    sd["mlp.0.weight"] = torch.cat([w, torch.zeros(w.shape[0], extra)], 1)
    sd["obs_normalizer._mean"] = torch.cat([sd["obs_normalizer._mean"], torch.zeros(1, extra)], 1)
    sd["obs_normalizer._var"] = torch.cat([sd["obs_normalizer._var"], torch.ones(1, extra)], 1)
    sd["obs_normalizer._std"] = torch.cat([sd["obs_normalizer._std"], torch.ones(1, extra)], 1)
    return old

oa, oc = widen(c["actor_state_dict"], ea), widen(c["critic_state_dict"], ec)
# Adam moments have the same shapes as the weights: widen those too (zeros), so lr etc. are kept
for st in c["optimizer_state_dict"]["state"].values():
    for key in ("exp_avg", "exp_avg_sq"):
        t = st.get(key)
        if t is not None and t.ndim == 2 and t.shape[1] in (oa, oc):
            extra = ea if t.shape[1] == oa else ec
            st[key] = torch.cat([t, torch.zeros(t.shape[0], extra)], 1)
if len(sys.argv) > 5:                                   # forget how many samples the input scaling has seen, so it can adapt
    for sd in (c["actor_state_dict"], c["critic_state_dict"]):
        sd["obs_normalizer.count"] = torch.tensor(int(float(sys.argv[5])), dtype=torch.long)
torch.save(c, dst)
print("widened actor", oa, "->", oa + ea, "critic", oc, "->", oc + ec, "lr", c["optimizer_state_dict"]["param_groups"][0]["lr"])
