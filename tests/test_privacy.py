"""Privacy: uploads/reports never touch disk; clear wipes the session."""
import io
import os
import pathlib
import re
import tempfile
import unittest

import pandas as pd

from src.analyzer import clean, load_table
from src.privacy import (PRIVACY_NOTICE, clear_data_session, clear_derived,
                         fingerprint)
from src.report import build_report_data, export_excel, export_pdf
from src.sample_data import make_sample_sales

ROOT = pathlib.Path(__file__).resolve().parent.parent


def _snapshot(folder):
    return {str(p.relative_to(folder)): p.stat().st_size
            for p in pathlib.Path(folder).rglob("*") if p.is_file()}


class TestPrivacy(unittest.TestCase):
    def test_upload_and_report_write_no_files(self):
        df = make_sample_sales()
        csv_bytes = df.to_csv(index=False).encode()
        xlsx_buf = io.BytesIO()
        df.to_excel(xlsx_buf, index=False)
        with tempfile.TemporaryDirectory() as tmp:
            before = _snapshot(tmp)
            cwd = os.getcwd()
            os.chdir(tmp)
            try:
                for raw, name in [(csv_bytes, "secret.csv"),
                                  (xlsx_buf.getvalue(), "secret.xlsx")]:
                    loaded = clean(load_table(raw, name))
                    self.assertEqual(len(loaded), len(df))
                data = build_report_data(clean(load_table(csv_bytes, "s.csv")))
                pdf = export_pdf(data)
                xlsx = export_excel(data)
            finally:
                os.chdir(cwd)
            self.assertEqual(_snapshot(tmp), before)  # nothing written
        self.assertTrue(pdf.startswith(b"%PDF"))
        self.assertTrue(xlsx.startswith(b"PK"))  # zip-based xlsx, in memory

    def test_clear_wipes_session_and_bumps_uploader_nonce(self):
        state = {"uploaded_df": "rows", "uploaded_name": "s.csv",
                 "agent_memory": object(), "agent_run": object(),
                 "qa_answer": object(), "report_pdf": b"x",
                 "report_excel": b"y", "theme": "Dark", "uploader_nonce": 3}
        removed = clear_data_session(state)
        self.assertEqual(removed, 9)
        self.assertEqual(state, {"uploader_nonce": 4})
        # UI prefs (ui_*) are not data: theme survives a data wipe.
        state = {"dashboard_df": "rows", "ui_theme": "Dark",
                 "uploader_nonce": 4}
        clear_data_session(state)
        self.assertEqual(state, {"ui_theme": "Dark",
                                 "uploader_nonce": 5})

    def test_clear_derived_keeps_current_upload(self):
        state = {"uploaded_df": "rows", "uploaded_fingerprint": "abc",
                 "agent_run": 1, "qa_answer": 2, "report_pdf": b"x"}
        clear_derived(state)
        self.assertEqual(state, {"uploaded_df": "rows",
                                 "uploaded_fingerprint": "abc"})

    def test_fingerprint_detects_change_without_storing_rows(self):
        self.assertEqual(fingerprint(b"a,b\n1,2", "x.csv"),
                         fingerprint(b"a,b\n1,2", "x.csv"))
        self.assertNotEqual(fingerprint(b"a,b\n1,2", "x.csv"),
                            fingerprint(b"a,b\n1,3", "x.csv"))

    def test_no_disk_writes_or_row_logging_in_app_code(self):
        # sample_data.py / scripts only write SYNTHETIC demo files; the
        # upload path (app.py + src/) must never write or log user data.
        banned = re.compile(
            r"\.to_csv\(|\.to_excel\(|\.to_pickle\(|open\([^)]*['\"][wa]"
            r"|import logging|logging\.|\bprint\(")
        offenders = []
        for path in [ROOT / "app.py", *sorted((ROOT / "src").glob("*.py"))]:
            if path.name == "sample_data.py":
                continue
            for i, line in enumerate(path.read_text().splitlines(), 1):
                if not banned.search(line):
                    continue
                # report.py writes only into an in-memory BytesIO writer.
                if path.name == "report.py" and ".to_excel(" in line:
                    continue
                # Power BI pack/PBIP: to_csv() with no path returns a
                # string written into an in-memory zip the user
                # downloads (privacy-warned); never a disk path.
                if path.name in ("powerbi.py", "powerbi_pbip.py") \
                        and ".to_csv(index=False)" in line:
                    continue
                offenders.append(f"{path.name}:{i}: {line.strip()}")
        self.assertEqual(offenders, [])

    def test_privacy_notice_is_honest(self):
        for phrase in ["session", "never saved to disk", "never",
                       "Clear my data", "download"]:
            self.assertIn(phrase, PRIVACY_NOTICE)


if __name__ == "__main__":
    unittest.main()
