from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "demo"
DATA.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(42)

n = 150
sample_id = [f"plant_{i:03d}" for i in range(n)]
pop = rng.choice(["A", "B", "C"], size=n)
pop_effect = pd.Series(pop).map({"A": -0.8, "B": 0.2, "C": 0.8}).to_numpy()

geno_cols = [f"SNP_{i:03d}" for i in range(1, 81)]
geno = rng.binomial(2, 0.35, size=(n, len(geno_cols)))
for i in range(10):
    geno[:, i] = rng.binomial(2, np.clip(0.32 + 0.08 * pop_effect, 0.05, 0.9))

expr_cols = [f"GENE_{i:03d}" for i in range(1, 41)]
expr = rng.normal(0, 1, size=(n, len(expr_cols)))
for i in range(6):
    expr[:, i] += 0.55 * geno[:, i] + 0.25 * pop_effect + rng.normal(0, 0.2, n)

meth_cols = [f"METH_{i:03d}" for i in range(1, 31)]
meth = rng.beta(2, 5, size=(n, len(meth_cols)))
for i in range(4):
    meth[:, i] = np.clip(0.35 + 0.08 * geno[:, i+12] - 0.03 * expr[:, i] + rng.normal(0, 0.04, n), 0.01, 0.99)

trait = 40 + 1.8*geno[:,2] - 1.1*geno[:,15] + 1.2*expr[:,0] + 0.9*expr[:,5] - 2.5*meth[:,1] + pop_effect + rng.normal(0, 2.0, n)

pd.DataFrame(geno, columns=geno_cols).assign(sample_id=sample_id).loc[:, ["sample_id"]+geno_cols].to_csv(DATA/"genotype_demo.csv", index=False)
pd.DataFrame(expr, columns=expr_cols).assign(sample_id=sample_id).loc[:, ["sample_id"]+expr_cols].to_csv(DATA/"transcriptome_demo.csv", index=False)
pd.DataFrame(meth, columns=meth_cols).assign(sample_id=sample_id).loc[:, ["sample_id"]+meth_cols].to_csv(DATA/"methylome_demo.csv", index=False)
pd.DataFrame({"sample_id": sample_id, "seed_weight_demo": trait.round(3), "data_status": "synthetic_demo"}).to_csv(DATA/"phenotype_demo.csv", index=False)
pd.DataFrame({"sample_id": sample_id, "population": pop, "data_status": "synthetic_demo"}).to_csv(DATA/"sample_metadata.csv", index=False)
print(f"Wrote demo data to {DATA}")
