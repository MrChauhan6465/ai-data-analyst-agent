"""Regression: Prepare exports -> next rerun crashed with
UnboundLocalError (_cust_export defined only inside the button block,
used by the Power BI download on later reruns), and the Power BI /
PBIP buttons disappeared. Exports must persist in session state and
every download button must survive plain reruns."""
import os


def test_prepare_exports_then_rerun_keeps_all_download_buttons():
    from streamlit.testing.v1 import AppTest
    app_path = os.path.join(os.path.dirname(__file__), "..", "app.py")
    at = AppTest.from_file(app_path, default_timeout=300).run()
    assert not at.exception, at.exception
    at.selectbox(key="sample_kind").set_value("Sales sample").run()
    at.button(key="submit_btn").click().run()
    assert not at.exception, at.exception
    at.button(key="prepare_report").click().run()
    assert not at.exception, at.exception
    # BI artifacts persisted alongside HTML/PDF/Excel (zip magic).
    for key in ("report_html", "report_pdf", "report_excel",
                "report_powerbi", "report_pbip"):
        assert at.session_state[key], key
    assert at.session_state["report_powerbi"][:2] == b"PK"
    assert at.session_state["report_pbip"][:2] == b"PK"
    expected = {"dl_html", "dl_pdf", "dl_excel", "dl_powerbi", "dl_pbip"}
    # The crash happened on the rerun AFTER Prepare (button False).
    for _ in range(2):
        at.run()
        assert not at.exception, at.exception
        keys = {b.key for b in at.download_button}
        assert expected <= keys, keys


def test_bi_exports_are_wiped_with_other_data_state():
    from src.privacy import DATA_SESSION_KEYS
    assert "report_powerbi" in DATA_SESSION_KEYS
    assert "report_pbip" in DATA_SESSION_KEYS
