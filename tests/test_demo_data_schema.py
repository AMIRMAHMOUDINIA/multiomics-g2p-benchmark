from pathlib import Path
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]
def test_schema():
    geno = pd.read_csv(ROOT / "data/demo/genotype_demo.csv")
    pheno = pd.read_csv(ROOT / "data/demo/phenotype_demo.csv")
    assert "sample_id" in geno.columns
    assert "seed_weight_demo" in pheno.columns
    assert len(geno) == len(pheno)
