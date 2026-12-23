"""Best-practice cleaning: no random delete, date formats/functions,
types, per-column missing strategy, duplicates, outliers, audit,
reversible."""
import pandas as pd
import pytest

from src.cleaning import (add_date_parts, clean_data, detect_date_format,
                          infer_column_type, parse_date_series,
                          recommend_missing_strategy, restore_original,
                          validate_data)


def messy():
    return pd.DataFrame({
        "customer_id": ["C1", "C2", "C3", "C3", "C5", None],
        "email": ["A@X.com", "b@x.com", "c@x.com", "c@x.com",
                  "unknown", "f@x.com"],
        "order_date": ["01/02/2026", "15/02/2026", "2026-03-01",
                       "2026-03-01", "not-a-date", "05/04/2026"],
        "amount": ["₹1,000", "2000", "3000", "3000", "bad", None],
        "quantity": [1.0, 2.0, 3.0, 3.0, -1.0, 1000.0],
        "is_member": ["Yes", "No", "Yes", "Yes", None, "No"],
        "region": [" North ", "north", "South", "South", None, "East"],
    })


def test_no_random_delete_by_default():
    df = messy()
    result = clean_data(df)  # all defaults
    assert len(result["df"]) == len(df)
    assert set(df.columns) <= set(result["df"].columns)
    assert result["dropped_row_ids"] == []
    assert result["removed_columns"] == []
    # Duplicates/outliers/missing are still there, untouched.
    assert result["after"]["duplicate_rows"] >= 1


def test_reversible_restore_exact_original():
    df = messy()
    result = clean_data(df, missing="drop_rows", duplicates="drop_exact",
                        outliers="drop")
    assert len(result["df"]) < len(df)
    restored = restore_original(result)
    pd.testing.assert_frame_equal(restored, df)
    assert result["reversible"] is True
    assert result["dropped_row_ids"]
    assert not result["audit"].empty
    assert result["audit"]["reversible"].all()
    assert result["changed_cells"] >= len(result["change_log"])


def test_date_format_detection_and_ambiguity():
    info = detect_date_format(pd.Series(
        ["01/02/2026", "15/02/2026", "03/04/2026"]))
    assert info["label"] == "DD/MM/YYYY" and not info["ambiguous"]
    amb = detect_date_format(pd.Series(["01/02/2026", "03/04/2026"]))
    assert amb["ambiguous"] is True
    parsed, pinfo = parse_date_series(
        pd.Series(["01/02/2026"]), dayfirst=True)
    assert parsed.iloc[0] == pd.Timestamp("2026-02-01")
    parsed_us, _ = parse_date_series(
        pd.Series(["01/02/2026"]), dayfirst=False)
    assert parsed_us.iloc[0] == pd.Timestamp("2026-01-02")
    # Excel serial + epoch + explicit format + timezone.
    excel, einfo = parse_date_series(pd.Series([46023, 46024]))
    assert einfo["format"] == "excel_serial"
    assert excel.iloc[0].year == 2026
    epoch, _ = parse_date_series(pd.Series([1767225600, 1767312000]))
    assert epoch.iloc[0] == pd.Timestamp("2026-01-01")
    explicit, _ = parse_date_series(
        pd.Series(["2026-01-05"]), date_format="YYYY-MM-DD")
    assert explicit.iloc[0] == pd.Timestamp("2026-01-05")
    tz = pd.Series(pd.to_datetime(["2026-01-01 05:30"]).tz_localize(
        "Asia/Kolkata"))
    parsed_tz, _ = parse_date_series(tz)
    assert parsed_tz.iloc[0] == pd.Timestamp("2026-01-01 00:00")


def test_date_parts_function():
    df = pd.DataFrame({"order_date": pd.to_datetime(
        ["2026-01-05", "2026-04-10"])})  # Mon, Fri
    added = add_date_parts(df, ["order_date"])
    assert set(added) == {"order_date_year", "order_date_month",
                          "order_date_day", "order_date_weekday",
                          "order_date_quarter"}
    assert df["order_date_weekday"].tolist() == ["Monday", "Friday"]
    assert df["order_date_quarter"].tolist() == [1, 2]
    result = clean_data(messy(), add_date_parts_flag=True)
    assert "order_date_year" in result["added_columns"]


def test_type_inference_and_conversion():
    df = messy()
    assert infer_column_type(df["customer_id"], "customer_id") == "id"
    assert infer_column_type(df["order_date"], "order_date") == "date"
    assert infer_column_type(df["is_member"], "is_member") == "boolean"
    assert infer_column_type(df["quantity"], "quantity") == "integer"
    result = clean_data(df)
    cleaned = result["df"]
    assert str(cleaned["is_member"].dtype) == "boolean"
    assert str(cleaned["quantity"].dtype) in ("int64", "Int64")
    assert pd.api.types.is_datetime64_any_dtype(cleaned["order_date"])
    assert cleaned["email"].dropna().str.islower().all()
    steps = set(result["audit"]["step"])
    assert {"date_parse", "text_to_boolean", "sentinel_to_missing"} <= steps


def test_missing_strategy_by_column_recommendations():
    df = pd.DataFrame({
        "customer_id": ["C1", None, "C3"] + ["C4"] * 21,
        "skewed_sales": [100.0, 110.0, None] + [100.0] * 20
                        + [100000.0],
        "region": ["North", None, "South"] * 8,
        "mostly_empty": [1.0] + [None] * 23,
    })
    rec = recommend_missing_strategy(df)
    assert rec["customer_id"]["strategy"] == "keep"
    assert rec["skewed_sales"]["strategy"] == "impute_median"
    assert rec["region"]["strategy"] in ("impute_mode", "impute_unknown")
    assert rec["mostly_empty"]["strategy"] == "flag"
    validation = validate_data(df)
    table = validation["table"].set_index("column")
    assert table.loc["customer_id", "recommended_missing"] == "keep"
    assert "inferred_type" in validation["table"].columns
    assert "date_format" in validation["table"].columns


def test_per_column_missing_strategies():
    df = pd.DataFrame({
        "a": [1.0, None, 3.0, None, 5.0],
        "b": ["x", None, "y", None, "x"],
        "c": [10.0, None, None, 40.0, 50.0],
        "d": [1.0, None, 1.0, None, 1.0],
        "e": [None, 2.0, 3.0, 4.0, 5.0],
    })
    result = clean_data(df, per_column_missing={
        "a": "interpolate", "b": "impute_unknown", "c": "ffill",
        "d": "flag", "e": "bfill"})
    cleaned = result["df"]
    assert cleaned["a"].tolist() == [1.0, 2.0, 3.0, 4.0, 5.0]
    assert cleaned["b"].tolist()[1] == "Unknown"
    assert cleaned["c"].tolist() == [10.0, 10.0, 10.0, 40.0, 50.0]
    assert cleaned["d_was_missing"].tolist() == \
        [False, True, False, True, False]
    assert cleaned["e"].tolist()[0] == 2.0
    assert len(cleaned) == 5  # nothing deleted
    with pytest.raises(ValueError):
        clean_data(df, per_column_missing={"nope": "keep"})
    with pytest.raises(ValueError):
        clean_data(df, per_column_missing={"a": "guess"})


def test_duplicates_flag_and_subset_drop():
    df = pd.DataFrame({"id": [1, 1, 2, 2], "v": [10, 10, 20, 99]})
    flagged = clean_data(df, duplicates="flag")
    assert len(flagged["df"]) == 4
    assert flagged["df"]["is_exact_duplicate"].tolist() == \
        [True, True, False, False]
    subset = clean_data(df, duplicates="drop_keep_last",
                        duplicate_subset=["id"])
    assert subset["df"]["v"].tolist() == [10, 99]
    assert subset["dropped_row_ids"] == [0, 2]


def test_outliers_flag_methods_no_delete():
    df = pd.DataFrame({"sales": [100.0] * 50 + [100000.0],
                       "quantity": list(range(50)) + [500]})
    for method in ("iqr", "mad", "zscore"):
        flagged = clean_data(df, outliers="flag", outlier_method=method)
        assert len(flagged["df"]) == len(df)
        assert flagged["df"]["sales"].max() == 100000.0  # unchanged
    assert "is_outlier_any" in flagged["df"].columns
    capped = clean_data(df, outliers="cap", outlier_method="mad")
    assert capped["df"]["sales"].max() < 100000.0
    with pytest.raises(ValueError):
        clean_data(df, outliers="flag", outlier_method="guess")
