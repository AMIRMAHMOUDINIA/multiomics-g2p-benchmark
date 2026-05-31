from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
def test_outputs_exist():
    for rel in ["results/performance_metrics.csv", "results/feature_importance.csv", "results/interpretable_candidate_summary.csv", "results/model_performance_comparison.png", "results/top_features_plot.png"]:
        path = ROOT / rel
        assert path.exists()
        assert path.stat().st_size > 0
