# Fixture for src/spatial/anchorScreen.test.ts ("anchorScreen against scipy"): scipy spearmanr
# rho, and the exact |rho| permutation p over every shuffle of the finite anchor values
# (SIMBA's rule: missing anchors stay put). Needs numpy and scipy:
#   python scripts/anchor-screen-scipy-fixture.py
import itertools, json
import numpy as np
from scipy.stats import spearmanr
nan = float("nan")
anchor = [0.3, 1.2, nan, 0.7, 2.5, 1.2, 0.1, 3.3, 1.9]
features = {
  "ties": [1, 2, 2, 3, 5, 2, 1, 4, 4],
  "gap": [0.5, nan, 0.9, 0.4, 2.0, 1.1, 0.2, nan, 1.5],
  "neg": [9.0, 7.5, 1.0, 6.0, 2.0, 5.5, 8.0, 0.5, 3.0],
  "weak": [0.2, 0.9, 0.4, 0.1, 0.6, 0.3, 0.8, 0.5, 0.7],
}
a = np.array(anchor)
fin = np.flatnonzero(np.isfinite(a))
def rho(av, f):
  f = np.asarray(f, float); m = np.isfinite(av) & np.isfinite(f)
  return spearmanr(av[m], f[m]).statistic
out = {"anchor": anchor, "features": features, "rho": {}, "p_exact": {}, "n_perms": 0}
perms = list(itertools.permutations(range(len(fin))))
out["n_perms"] = len(perms)
for name, f in features.items():
  obs = rho(a, f)
  ext = 0
  for p in perms:
    b = a.copy(); b[fin] = a[fin[list(p)]]
    r = rho(b, f)
    if np.isfinite(r) and abs(r) >= abs(obs) - 1e-12: ext += 1
  out["rho"][name] = float(obs)
  out["p_exact"][name] = ext / len(perms)
print(json.dumps(out, indent=1).replace("NaN", "null"))
