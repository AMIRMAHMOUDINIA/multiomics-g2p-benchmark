from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import pearsonr
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.model_selection import KFold, GroupKFold, cross_validate, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "demo"
RESULTS = ROOT / "results"
RESULTS.mkdir(parents=True, exist_ok=True)

def rmse(a, b):
    return float(np.sqrt(mean_squared_error(a, b)))

def modality(f):
    return "genotype" if f.startswith("SNP_") else "transcriptome" if f.startswith("GENE_") else "methylome"

def scan(df, y, prefix, outfile):
    rows=[]
    for col in [c for c in df.columns if c.startswith(prefix)]:
        r,p = pearsonr(df[col].to_numpy(), y)
        rows.append({"feature": col, "pearson_r": r, "p_value": p, "minus_log10_p": -np.log10(max(p,1e-300)), "data_status":"synthetic_demo"})
    out=pd.DataFrame(rows).sort_values("p_value")
    out.to_csv(RESULTS/outfile, index=False)
    return out

def main():
    geno=pd.read_csv(DATA/"genotype_demo.csv")
    expr=pd.read_csv(DATA/"transcriptome_demo.csv")
    meth=pd.read_csv(DATA/"methylome_demo.csv")
    pheno=pd.read_csv(DATA/"phenotype_demo.csv")
    meta=pd.read_csv(DATA/"sample_metadata.csv")
    df=geno.merge(expr,on="sample_id").merge(meth,on="sample_id").merge(pheno,on="sample_id").merge(meta,on="sample_id")
    feature_cols=[c for c in df.columns if c.startswith(("SNP_","GENE_","METH_"))]
    X=df[feature_cols]
    y=df["seed_weight_demo"].to_numpy()
    groups=df["population"].to_numpy()
    models={
        "ridge_regression": Pipeline([("scale", StandardScaler()), ("model", Ridge(alpha=8.0))]),
        "random_forest": RandomForestRegressor(n_estimators=80, min_samples_leaf=4, random_state=42, n_jobs=1),
    }
    rows=[]
    cv=KFold(n_splits=5, shuffle=True, random_state=42)
    for name, model in models.items():
        scores=cross_validate(model, X, y, cv=cv, scoring={"r2":"r2", "rmse":"neg_root_mean_squared_error", "mae":"neg_mean_absolute_error"})
        rows.append({"model":name,"validation_scheme":"5fold_cv","r2_mean":scores["test_r2"].mean(),"r2_sd":scores["test_r2"].std(),"rmse_mean":-scores["test_rmse"].mean(),"mae_mean":-scores["test_mae"].mean(),"data_status":"synthetic_demo"})
        pred=cross_val_predict(model, X, y, cv=GroupKFold(n_splits=3).split(X,y,groups=groups))
        rows.append({"model":name,"validation_scheme":"population_holdout_group_cv","r2_mean":r2_score(y,pred),"r2_sd":np.nan,"rmse_mean":rmse(y,pred),"mae_mean":mean_absolute_error(y,pred),"data_status":"synthetic_demo"})
    metrics=pd.DataFrame(rows)
    metrics.to_csv(RESULTS/"performance_metrics.csv", index=False)
    # compatibility alias
    metrics.to_csv(RESULTS/"model_performance.csv", index=False)

    ridge=models["ridge_regression"].fit(X,y)
    rf=models["random_forest"].fit(X,y)
    ridge_abs=np.abs(ridge.named_steps["model"].coef_)
    rf_imp=rf.feature_importances_
    imp=pd.DataFrame({"feature":feature_cols,"modality":[modality(f) for f in feature_cols],"ridge_abs_coef":ridge_abs,"random_forest_importance":rf_imp,"data_status":"synthetic_demo"})
    imp["combined_rank_score"]=imp["ridge_abs_coef"].rank(ascending=False)+imp["random_forest_importance"].rank(ascending=False)
    imp=imp.sort_values("combined_rank_score")
    imp.to_csv(RESULTS/"feature_importance.csv", index=False)

    gwas=scan(geno.merge(pheno,on="sample_id"), y, "SNP_", "gwas_style_snp_associations.csv")
    egwas=scan(expr.merge(pheno,on="sample_id"), y, "GENE_", "egwas_style_expression_associations.csv")
    top_assoc=set(gwas.head(20)["feature"]).union(set(egwas.head(20)["feature"]))
    cand=imp.head(25).copy()
    cand["supported_by_model"]=True
    cand["supported_by_association_scan"]=cand["feature"].isin(top_assoc)
    cand["synthetic_biological_role"]=cand["modality"].map({"genotype":"marker-level signal","transcriptome":"expression-level signal","methylome":"regulatory-layer signal"})
    cand["validation_priority"]=np.where(cand["supported_by_association_scan"],"higher_demo_priority","model_rank_only")
    cand.to_csv(RESULTS/"interpretable_candidate_summary.csv", index=False)

    fig, ax = plt.subplots(figsize=(7,4.5))
    p=metrics[metrics["validation_scheme"]=="5fold_cv"]
    ax.bar(p["model"], p["r2_mean"], yerr=p["r2_sd"], capsize=4)
    ax.set_ylabel("Cross-validated R²")
    ax.set_title("Model performance on synthetic trait")
    ax.set_ylim(0,1)
    fig.tight_layout(); fig.savefig(RESULTS/"model_performance_comparison.png", dpi=180); plt.close(fig)

    top=imp.head(15).iloc[::-1]
    fig, ax=plt.subplots(figsize=(7,5))
    ax.barh(top["feature"], top["random_forest_importance"])
    ax.set_xlabel("Random forest importance")
    ax.set_title("Top ranked features")
    fig.tight_layout(); fig.savefig(RESULTS/"top_features_plot.png", dpi=180); plt.close(fig)
    fig, ax=plt.subplots(figsize=(7,5)); ax.barh(top["feature"], top["random_forest_importance"]); ax.set_xlabel("Random forest importance"); ax.set_title("Top ranked features"); fig.tight_layout(); fig.savefig(RESULTS/"top_features.png", dpi=180); plt.close(fig)

    pred=cross_val_predict(models["ridge_regression"], X, y, cv=cv)
    fig, ax=plt.subplots(figsize=(5,5)); ax.scatter(y,pred,alpha=.75); mn=min(y.min(),pred.min()); mx=max(y.max(),pred.max()); ax.plot([mn,mx],[mn,mx],linestyle='--'); ax.set_xlabel("Observed"); ax.set_ylabel("Predicted"); ax.set_title("Predicted vs observed"); fig.tight_layout(); fig.savefig(RESULTS/"predicted_vs_observed_ridge.png", dpi=180); plt.close(fig)
    print(f"Wrote analysis outputs to {RESULTS}")

if __name__ == "__main__":
    main()
