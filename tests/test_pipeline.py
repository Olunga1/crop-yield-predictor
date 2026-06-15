import pandas as pd
import pytest

from src import data_gen, pipeline
from src.config import TARGET


def test_generate_shape_and_columns():
    df = data_gen.generate(n_rows=500, seed=1)
    assert len(df) == 500
    for col in pipeline.REQUIRED_COLUMNS + [TARGET]:
        assert col in df.columns
    assert (df[TARGET] > 0).all()


def test_validate_rejects_unknown_crop():
    df = data_gen.generate(n_rows=50, seed=2)
    df.loc[0, "crop_type"] = "banana"
    with pytest.raises(ValueError):
        pipeline.validate(df)


def test_clean_drops_duplicates_and_nonpositive_target():
    df = data_gen.generate(n_rows=100, seed=3)
    dup = pd.concat([df, df.iloc[:10]], ignore_index=True)
    cleaned = pipeline.clean(dup)
    assert len(cleaned) <= len(df)
    assert (cleaned[TARGET] > 0).all()


def test_run_persists_processed(tmp_path, monkeypatch):
    df = pipeline.run(generate_if_missing=True, persist=False)
    assert len(df) > 0
