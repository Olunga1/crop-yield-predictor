from src import data_gen
from src import model as model_module


def test_train_and_predict_interval():
    df = data_gen.generate(n_rows=1500, seed=6)
    result = model_module.train(df=df, persist=False)
    # Synthetic data has real structure; the model should fit reasonably well.
    assert result.metrics["r2"] > 0.6
    assert result.metrics["rmse"] > 0
    assert len(result.feature_importances) > 0

    preds = model_module.predict_with_interval(result.model, df.head(20))
    assert len(preds) == 20
    assert (preds["lower"] <= preds["prediction"]).all()
    assert (preds["prediction"] <= preds["upper"]).all()
    assert (preds["lower"] >= 0).all()
