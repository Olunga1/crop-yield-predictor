from src import data_gen, features


def test_add_domain_features_adds_columns():
    df = data_gen.generate(n_rows=100, seed=4)
    out = features.add_domain_features(df)
    for col in features.DERIVED_NUMERIC:
        assert col in out.columns
    assert (out["total_npk"] >= 0).all()
    assert (out["ph_deviation"] >= 0).all()


def test_preprocessor_fit_transform():
    df = features.add_domain_features(data_gen.generate(n_rows=200, seed=5))
    pre = features.build_preprocessor()
    x = df[features.NUMERIC_FEATURES + features.CATEGORICAL]
    transformed = pre.fit_transform(x)
    names = features.feature_names(pre)
    assert transformed.shape[0] == 200
    assert transformed.shape[1] == len(names)
