"""Generic all-domain/DB final audit regressions (not one dataset)."""
import io
import sqlite3
import unittest
import zipfile

import numpy as np
import pandas as pd

from src.agent import answer_question
from src.analyzer import (category_data, clean, dataset_fingerprint,
                          is_id_like, measure_kind, parse_numeric_value,
                          profile)
from src.charts import build_chart
from src.database import (DatabaseError_, sqlite_query, table_select_sql,
                          validate_select)
from src.forecast import forecast, measure_bounds
from src.html_dashboard import export_interactive_html
from src.powerbi import build_powerbi_pack, dax_measures
from src.powerbi_pbip import semantic_model_tmdl
from src.report import build_report_data, export_excel, export_pdf
from src.semantics import apply_overrides
from src.workbook import join_tables


def monthly(**cols):
    n = len(next(iter(cols.values())))
    dates = [pd.Timestamp(2023, 1, 1) + pd.offsets.MonthBegin(i % 12)
             for i in range(n)]
    return clean(pd.DataFrame({"date": dates, **cols}))


class TestGenericSemantics(unittest.TestCase):
    def test_snapshot_measures_never_summed_across_dates(self):
        for col in ("headcount", "occupied_beds", "backlog",
                    "enrolled_students", "active_users",
                    "outstanding_amount", "market_cap"):
            df = monthly(**{col: list(range(100, 112))})
            self.assertEqual(measure_kind(df, col), "cumulative", col)
        for col in ("gpa", "tenure_years", "demand_mw", "voltage_kv",
                    "unit_cost", "reorder_point", "average_order_value",
                    "revenue_per_customer", "pass_percentage"):
            df = monthly(**{col: [1.0] * 12})
            self.assertIn(measure_kind(df, col), ("level", "rate"), col)

    def test_id_like_generic(self):
        for col in ("order_number", "customer_code", "sku",
                    "phone_number", "account_number", "film_id:1",
                    "customer_id:2", "month", "quarter"):
            self.assertTrue(is_id_like(col), col)
        df = monthly(sales=[10] * 12, order_number=list(range(1001, 1013)))
        self.assertNotIn("order_number", profile(df).numeric_cols)

    def test_binary_flow_count_stays_flow(self):
        df = monthly(sales=[0, 1] * 6, is_active=[0, 1] * 6)
        self.assertEqual(measure_kind(df, "sales"), "flow")
        self.assertEqual(measure_kind(df, "is_active"), "binary")

    def test_percent_cleaning_and_numeric_parsing(self):
        df = clean(pd.DataFrame(
            {"discount_pct": ["10%", "0.5%", "20%"]}))
        self.assertEqual(list(df["discount_pct"]), [10, 0.5, 20])
        self.assertEqual(parse_numeric_value("1200,50"), 1200.50)
        self.assertEqual(parse_numeric_value("₹(500)"), -500)
        self.assertEqual(parse_numeric_value("−500"), -500)

    def test_fingerprint_stable(self):
        df = pd.DataFrame({"region": ["West", "East"], "sales": [1, 2]})
        self.assertEqual(dataset_fingerprint(df),
                         dataset_fingerprint(df.copy()))

    def test_semantics_overrides_reuse_parsers(self):
        df = pd.DataFrame({"amount": ["(1,200)", "1e5", "1.5 lakh"],
                           "when": ["2024-01-05", "01/02/2024",
                                    "2024-03-01"]})
        out, _ = apply_overrides(df, {"amount": "measure_sum",
                                      "when": "date"})
        self.assertEqual(list(out["amount"]), [-1200, 100000, 150000])
        self.assertEqual(str(out["when"].iloc[0].date()), "2024-01-05")
        self.assertEqual(str(out["when"].iloc[1].date()), "2024-02-01")


class TestGenericQA(unittest.TestCase):
    def setUp(self):
        rows = []
        for i, (region, sales) in enumerate(
                [("West", 100), ("East", 50)] * 6):
            rows.append({"date": pd.Timestamp(2024, 1, 1)
                         + pd.offsets.MonthBegin(i),
                         "region": region, "sales": sales,
                         "conversion_rate": 0.1})
        self.df = clean(pd.DataFrame(rows))

    def test_multi_value_filter_and_share_and_bare_refusal(self):
        self.assertIn("900", answer_question(
            "total sales in West and East", self.df).text)
        self.assertIn("66.7%", answer_question(
            "share of sales by region", self.df).text)
        self.assertIn("can't answer", answer_question(
            "mortality rate", self.df).text)
        self.assertIn("can't answer", answer_question(
            "average interest rate", self.df).text)

    def test_latest_snapshot_and_dates(self):
        df = monthly(dept=["Eng"] * 12, headcount=list(range(100, 112)))
        self.assertIn("111", answer_question(
            "latest headcount", df).text)
        self.assertIn("100", answer_question(
            "sales in Jan", self.df).text)
        self.assertIn("250", answer_question(
            "sales in Q1 2024", self.df).text)

    def test_alias_underscore_columns(self):
        df = monthly(market_cap=[100.0] * 12, book_value=[50.0] * 12)
        self.assertIn("100", answer_question(
            "average market cap", df).text)


class TestDatabaseGeneric(unittest.TestCase):
    def _db(self):
        conn = sqlite3.connect(":memory:")
        conn.execute("CREATE TABLE film (title TEXT)")
        conn.executemany("INSERT INTO film VALUES (?)",
                         [("A/*b*/c",), ("update me",)])
        conn.execute('CREATE TABLE "2024 sales-orders" (x INTEGER)')
        data = conn.serialize(); conn.close()
        return data

    def test_literals_not_corrupted_or_blocked(self):
        data = self._db()
        out = sqlite_query(data, "SELECT 'a/*b*/c' AS x")
        self.assertEqual(out.df.iloc[0, 0], "a/*b*/c")
        out = sqlite_query(
            data, "SELECT title FROM film WHERE title LIKE '%update%'")
        self.assertEqual(len(out.df), 1)
        self.assertIn("replace(title", validate_select(
            "SELECT replace(title,'A','B') FROM film"))
        with self.assertRaises(DatabaseError_):
            validate_select("SELECT pg_read_file('/etc/passwd')")
        with self.assertRaises(DatabaseError_):
            validate_select("SELECT * FROM t; DELETE FROM t")

    def test_generic_table_names(self):
        self.assertIn('"2024 sales-orders"',
                      table_select_sql("2024 sales-orders"))


class TestJoinGeneric(unittest.TestCase):
    def test_key_types_and_nan(self):
        left = pd.DataFrame({"id": [1, 2, None], "v": [10, 20, 30]})
        right = pd.DataFrame({"id": ["001", "2.0", None],
                              "w": [1, 2, 3]})
        merged, report = join_tables(left, right, "id")
        self.assertEqual(report["matched_left_rows"], 2)
        self.assertEqual(len(merged), 3)
        self.assertTrue(merged["w"].isna().iloc[2])

    def test_explosion_refused_before_materialising(self):
        left = pd.DataFrame({"id": [1] * 1500})
        right = pd.DataFrame({"id": [1] * 1500})
        with self.assertRaises(ValueError):
            join_tables(left, right, "id")


class TestExportsGeneric(unittest.TestCase):
    def test_other_collision_and_hbar(self):
        df = clean(pd.DataFrame({
            "cat": ["Other"] + [f"C{i}" for i in range(15)],
            "sales": [5000] + [100] * 15}))
        data = category_data(df, category="cat", measure="sales",
                             top_n=10, include_other=True)
        self.assertEqual(list(data["cat"]).count("Other"), 1)
        fig = build_chart(data, "cat", "value", "Horizontal bar")
        self.assertTrue(fig.data)

    def test_html_empty_and_bool_and_sample_warning(self):
        self.assertTrue(export_interactive_html(clean(pd.DataFrame())))
        df = clean(pd.DataFrame({"active": [True, False] * 10,
                                 "sales": range(20)}))
        html = export_interactive_html(df).decode()
        self.assertIn('"True"', html)
        big = clean(pd.DataFrame({
            "cat": ["A"] * 20000 + ["B"] * 5000,
            "sales": [1] * 20000 + [100] * 5000}))
        html = export_interactive_html(big).decode()
        self.assertIn("systematic sample", html)
        self.assertIn('"B"', html)

    def test_excel_formula_sheet_and_pdf_unicode(self):
        df = clean(pd.DataFrame({
            "date": pd.date_range("2024-01-01", periods=12, freq="ME"),
            "region/city": ["=2+2", "North"] * 6,
            "राशि": list(range(100,112)), "sales": list(range(100,112))}))
        data = build_report_data(df)
        xlsx = export_excel(data)
        self.assertTrue(xlsx)
        import openpyxl
        book = openpyxl.load_workbook(io.BytesIO(xlsx))
        values = [c.value for ws in book.worksheets
                  for row in ws.iter_rows() for c in row]
        self.assertIn("'=2+2", values)
        self.assertTrue(export_pdf(data).startswith(b"%PDF"))

    def test_powerbi_escaping_and_dedupe(self):
        df = clean(pd.DataFrame({
            "sales]amount": [1.0, 2.0], "sales_amount": [1.0, 2.0],
            "Sales Amount": [1.0, 2.0], "sales-amount": [1.0, 2.0]}))
        dax = dax_measures(df)
        self.assertIn("[sales]]amount]", dax)
        labels = [line.split(" = ")[0] for line in dax.splitlines()
                  if " = " in line]
        self.assertEqual(len(labels), len(set(labels)))
        _model, table = semantic_model_tmdl(df)
        self.assertIn("sourceColumn: 'sales]amount'", table)
        pack = build_powerbi_pack(df)
        with zipfile.ZipFile(io.BytesIO(pack)) as zf:
            self.assertIn("model_schema.json", zf.namelist())


class TestForecastGeneric(unittest.TestCase):
    def test_bounds_scale_aware(self):
        df = monthly(conversion_rate=list(np.linspace(.7, .98, 12)),
                     humidity=list(np.linspace(70, 98, 12)),
                     rating=list(np.linspace(3.5, 4.9, 12)))
        self.assertEqual(measure_bounds(df, "conversion_rate")[1], 1.0)
        self.assertEqual(measure_bounds(df, "humidity")[1], 100.0)
        self.assertEqual(measure_bounds(df, "rating")[1], 5.0)

    def test_inf_history_refused(self):
        df = monthly(sales=[100, 110, float("inf")] + [130] * 9)
        result = forecast(df, measure="sales")
        self.assertFalse(result["ok"])


if __name__ == "__main__":
    unittest.main()
