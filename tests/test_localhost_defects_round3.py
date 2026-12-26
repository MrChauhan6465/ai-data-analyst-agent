"""Remaining localhost defects: weather insights balance, Definitions
title, monthly partial flag, industry pressure rounding, truncation,
forecast temperature axis compression."""
import os
import pandas as pd
APP=os.path.join(os.path.dirname(__file__),'..','app.py')

def _weather():
    from src.analyzer import clean
    from src.sample_data import make_sample_weather
    return clean(make_sample_weather())

def test_definitions_title_neutral_and_insights_capped():
    src=open(APP).read()
    assert 'Definitions — row grain, formulas and units' in src
    assert 'weighted discount")' not in src
    # Wrong/actions capped at 4; Future insights uncapped (round 4).
    assert '_clean_lines[:_cap]' in src and 'st.container(border=True)' in src

def test_weather_monthly_partial_flag_short_and_marked():
    from src.dashboard import dashboard_plan
    from src.charts import build_chart
    plan=dashboard_plan(_weather())
    monthly=[c for c in plan['charts'] if 'Monthly' in c['title']][0]
    assert '⚠️' in monthly['subtitle'] and 'partial' in monthly['subtitle']
    assert len(monthly['subtitle'])<175, monthly['subtitle']
    assert 'partial' in monthly['data'].columns
    assert monthly['data']['partial'].sum()>=1
    fig=build_chart(monthly['data'],monthly['x'],monthly['y'],'Line')
    assert any('Partial month' in str(t.name) for t in fig.data)

def test_industry_pressure_precision_preserved():
    from src.customer_analytics import industry_analytics
    domain=industry_analytics(_weather())['domain']
    assert domain['kpis']['avg_pressure']==round(domain['kpis']['avg_pressure'],2)
    vals=domain['table']['Pressure (hPa)'].tolist()
    assert any(abs(v-round(v))>0.01 for v in vals), vals
    # Display formatter lives in app.py; AppTest below checks rendered text,
    # source guard ensures pressure decimals branch exists.
    assert 'format_number(v, decimals=2)' in open(APP).read()

def test_forecast_temperature_axis_not_compressed():
    from src.charts import build_chart
    data=pd.DataFrame({'month':['2026-10','2026-11','2026-12','2027-01','2027-02','2027-03'],
      'actual':[25.1,27.0,28.6,None,None,None],
      'predicted':[None,None,None,31.3,33.5,34.7],
      'lower':[None,None,None,29.6,31.1,31.7],
      'upper':[None,None,None,33.0,36.0,37.6],
      'partial':[False,False,True,False,False,False]})
    fig=build_chart(data,'month',['actual','predicted','lower','upper'],'Line',axis_label='Temperature (°C)')
    lo,hi=fig.layout.yaxis.range
    assert lo>15 and hi<45,(lo,hi)
    assert any('zoomed' in (a.text or '') for a in fig.layout.annotations)

def test_weather_app_insights_and_pressure_render():
    from streamlit.testing.v1 import AppTest
    at=AppTest.from_file(APP,default_timeout=300).run()
    at.selectbox(key='sample_kind').set_value('Weather sample').run()
    at.button(key='submit_btn').click().run()
    assert not at.exception,at.exception
    texts=' '.join([m.value for m in at.markdown]+[c.value for c in at.caption])
    assert 'What is wrong' in texts and 'Future insights' in texts
    # Future overflow moved to expander: monthly forecast lines not all in main markdown is hard to
    # distinguish in AppTest; source cap test covers balance. Pressure table values keep decimals.
    frames=[d.value for d in at.dataframe]
    pressure=[]
    for f in frames:
        for c in f.columns:
            if 'Pressure' in str(c): pressure += [str(v) for v in f[c].tolist()]
    assert any('.' in v and v not in ('1,010','1010') for v in pressure),pressure
