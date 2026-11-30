import sys; sys.argv=["x"]
exec(open(__file__.replace('recheck_v2.py','recheck.py')).read().split('R = P / "reader/step0/results_step0b"')[0])
z = np.load(P / "reader/step0/scores_v2.npz", allow_pickle=True)
y, sid, valid = z["y"], z["sid"], z["valid"]
groups = [np.flatnonzero(sid == s) for s in range(sid.max() + 1)]
sc = np.flatnonzero(valid & (y >= 0)); print("rows", len(sc))
for c in ["B", "B_shift", "B_shift_even", "B_zero"]:
    print(c, "pre", round(bacc(hit(z[c][sc], y[sc]), y[sc]), 3), "post", round(bacc(hit(hmm(lsm(z[c]), groups)[sc], y[sc]), y[sc]), 3))
print("saved C", round(bacc(hit(z["C"][sc], y[sc]), y[sc]), 3), "C_shift", round(bacc(hit(z["C_shift"][sc], y[sc]), y[sc]), 3))
