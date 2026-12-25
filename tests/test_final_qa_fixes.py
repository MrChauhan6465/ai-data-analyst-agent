import json, re
from pathlib import Path
import pandas as pd
from src.agent import answer_question
from src.analyzer import clean, pretty_label
from src.dashboard import bullet_insights
from src.domain_analytics import domain_analysis
from src.html_dashboard import export_interactive_html
from src.sample_data import (make_sample_customers, make_sample_epidemic,
                             make_sample_sales, make_sample_stocks,
                             make_sample_weather)

def payload(html):
    script = re.search(r'<script>(.*)</script>', html, re.S).group(1)
    return json.loads(re.search(r'const DATA = (.*?);\nconst CFG', script, re.S).group(1).replace('<\\/','</')), script

def test_stocks_absent_measure_refused_and_latest_close_ranked():
    df = clean(make_sample_stocks())
    refused = answer_question('what is total dividend yield?', df).text
    assert "no 'dividend' measure" in refused and 'Latest Close' not in refused
    high = answer_question('which symbol has highest latest close?', df).text
    assert high.startswith('Highest latest close: GAMMA at ₹2,913')
    low = answer_question('which symbol has lowest latest close?', df).text
    assert low.startswith('Lowest latest close: BETA at ₹2,499')

def test_html_filters_before_kpis_range_and_multi_initial():
    html = export_interactive_html(clean(make_sample_sales()),
        initial_filters={'region': ['East','West']}).decode()
    assert html.index('🔎 Filters') < html.index('📊 Key numbers')
    data, script = payload(html)
    assert data['config']['initialFilters']['region'] == ['East','West']
    assert data['config']['rangeFilterCols']
    assert 'state.filters[c].includes' in script
    assert 'rangeFilterCols' in script and 'Reset' in html

def test_html_no_category_no_date_still_has_range_filters():
    df = pd.DataFrame({'Index': range(20), 'Incoming Calls': range(100,120),
                       'Answered Calls': range(90,110)})
    data, script = payload(export_interactive_html(clean(df)).decode())
    assert data['config']['filterCols'] == []
    assert data['config']['dateCol'] is None
    assert [x['col'] for x in data['config']['rangeFilterCols']][:2] == ['Incoming Calls','Answered Calls']
    assert 'Min ' in script and 'filteredRows' in script

def test_domain_neutral_actions_and_labels():
    for maker in (make_sample_weather, make_sample_stocks, make_sample_epidemic):
        actions = ' '.join(bullet_insights(clean(maker()))['actions']).lower()
        assert 'stock/people/budget' not in actions
    assert pretty_label('rca_correct') == 'RCA Correct'
    summary = domain_analysis(clean(make_sample_epidemic()))['summary']
    assert 'Latest 7 recorded days' in summary and 'prior 7 recorded days' in summary

def test_app_format_table_metric_value_and_score():
    # Importing app is heavy/Streamlit-warning prone; assert source contract
    # plus behaviour through the same pretty-label helper it uses.
    src = Path('app.py').read_text()
    assert 'pretty_label(str(v))' in src
    assert 'f"{float(v):.1f}"' in src
    assert 'qa_needs_recompute' in src
    assert 'Streamlit allows 50 MB uploads generally' in src
    assert '_unfiltered_df' in src and 'initial_filters=_initial' in src

def test_html_full_dataset_initial_south_region_can_change():
    # Regression: exact user file had only 151 South rows, no Region
    # filter, initialFilters={} and banner claimed all data.
    html = export_interactive_html(clean(make_sample_sales()),
        initial_filters={'region': ['South']}).decode()
    data, script = payload(html)
    assert data['config']['totalRows'] == 600
    assert len(data['rows']) == 600
    assert 'region' in data['config']['filterCols']
    assert set(data['config']['filterOptions']['region']) == {'East','North','South','West'}
    assert data['config']['initialFilters'] == {'region': ['South']}
    assert 'clamp(28px,4vw,37px)' in html
    assert 'fmtCell(r[c],c,r)' in script  # preview numbers formatted, not raw
    assert 'fmtAxis' in script

def test_html_chart_x_labels_never_clip_bottom():
    # Regression: user screenshot - Sales by Product labels rotated at
    # translate(x,h-8) ran below the canvas and were cut off.
    html = export_interactive_html(clean(make_sample_sales())).decode()
    _, script = payload(html)
    assert 'translate(x,h-8)' not in script
    assert 'h-8' not in script.split('function drawChart')[1].split('function renderFilters')[0]
    assert 'function xLabelLayout' in script
    assert 'Math.sin(Math.abs(angle))' in script  # padB from label extent
    assert script.count('drawXLabels(ctx,entries.map') >= 4  # bar/line/series
    assert 'canvas.style.height=h+"px"' in script  # canvas grows for labels
    assert 'fitLabel(ctx,e.label,padL-14)' in script  # horizontal bar
    assert 'const narrow=w<560' in script  # donut legend stacks on mobile

def test_html_x_label_layout_math_desktop_and_mobile():
    # Run the shipped JS helpers in node with a stub canvas context
    # (7px per char) and prove labels fit at desktop + mobile widths.
    import subprocess, textwrap
    html = export_interactive_html(clean(make_sample_sales())).decode()
    _, script = payload(html)
    helpers = script[script.index('function fitLabel'):
                     script.index('function drawChart')]
    js = helpers + textwrap.dedent('''
      const ctx={font:"",measureText:t=>({width:String(t).length*7})};
      const products=["Laptop","Tablet","Phone","Monitor","Headphones"];
      // Desktop card ~640px: plotW=640-78-28=534, step~107 -> horizontal
      let lay=xLabelLayout(ctx,products,534/5);
      console.log("desktop",lay.mode,lay.padB);
      // Mobile 360px: step~51 -> truncated horizontal, still no rotation
      lay=xLabelLayout(ctx,products,(360-78-28)/5);
      console.log("mobile",lay.mode,lay.padB);
      // Many long labels, narrow slots -> rotated with enough padB that
      // axisY+10+width*sin(angle) stays inside h=258+padB
      const long=Array.from({length:10},(_,i)=>"Very Long Category "+i);
      lay=xLabelLayout(ctx,long,25);
      const shown=Math.min(150,Math.max(...long.map(l=>l.length*7)));
      const bottom=(258+lay.padB)-lay.padB+10+shown*Math.sin(0.6);
      console.log("rotated",lay.mode,lay.padB,"bottom",Math.round(bottom),
                  "h",258+lay.padB);
      // Multi-word labels wrap to two lines when slots allow
      lay=xLabelLayout(ctx,["North Region","South Region"],80);
      console.log("wrapped",lay.mode,lay.padB);
    ''')
    out = subprocess.run(['node','-e',js], capture_output=True, text=True,
                         timeout=30)
    assert out.returncode == 0, out.stderr
    lines = dict(l.split(None,1) for l in out.stdout.strip().splitlines())
    assert lines['desktop'].startswith('horizontal')
    assert lines['mobile'].startswith('truncated')
    assert lines['wrapped'].startswith('wrapped')
    rot = lines['rotated'].split()
    assert rot[0] == 'rotated'
    bottom, height = int(rot[3]), int(rot[5])
    assert bottom <= height - 10  # label fully inside canvas

def test_forecast_and_insight_currency_symbols():
    from src.dashboard import bullet_insights
    from src.recommend import recommendations
    df = clean(make_sample_sales())
    future = ' '.join(bullet_insights(df)['future'])
    assert '₹' in future
    # Monthly forecast lines carry ₹ too, not only the total line
    monthly = [l for l in bullet_insights(df)['future'] if 'predicted ~' in l]
    assert monthly and all('₹' in l for l in monthly)
    evidence = ' '.join(r['evidence'] for r in recommendations(df))
    if 'contributes only' in evidence:
        assert 'contributes only ₹' in evidence
    src = Path('app.py').read_text()
    assert 'symbol=_money_symbol(df, fc_measure)' in src
    assert '2026-12-25 final-label-table-currency-fixes' in src

def test_plotly_axis_title_margin_and_currency_labels():
    # Regression: localhost screenshot clipped y titles ('ales (INR)',
    # 'ntity') and donut/bar Cr/L labels had no ₹.
    from src.charts import apply_chart_theme, build_chart
    from src.dashboard import dashboard_charts
    df = clean(make_sample_sales())
    specs = dashboard_charts(df)
    money = [c for c in specs if c.get('currency_symbol') == '₹']
    assert money and all('₹' not in c['axis_label'] for c in money)
    qty = [c for c in specs if 'quantity' in str(c['measure']).lower()]
    assert qty and qty[0]['currency_symbol'] == ''
    data = pd.DataFrame({'product': ['Laptop', 'Tablet', 'Phone'],
                         'value': [15400000, 12700000, 8215000]})
    for chart_type in ('Bar', 'Line', 'Area', 'Horizontal bar',
                       'Pie', 'Donut'):
        fig = build_chart(data, 'product', 'value', chart_type,
                          axis_label='Sales (INR)')
        apply_chart_theme(fig, text_size=20)
        if chart_type in ('Pie', 'Donut'):
            assert any('₹' in str(t) for t in fig.data[0].text)
            assert '₹' in fig.data[0].hovertemplate
        elif chart_type == 'Horizontal bar':
            assert fig.layout.margin.b >= 62
            assert fig.layout.xaxis.title.standoff <= 8
            assert all(str(t).startswith('₹')
                       for t in fig.layout.xaxis.ticktext if t != '₹0')
            assert any('₹' in str(t) for tr in fig.data
                       for t in (tr.text or []))
        else:
            assert fig.layout.margin.l >= 118
            assert fig.layout.yaxis.automargin
            assert fig.layout.yaxis.title.standoff <= 8
            assert fig.layout.yaxis.title.font.size <= 14
            assert fig.layout.yaxis.tickfont.size <= 13
            assert all(str(t).startswith('₹')
                       for t in fig.layout.yaxis.ticktext)
        if chart_type == 'Bar':
            assert any('₹' in str(t) for tr in fig.data
                       for t in (tr.text or []))
    # Quantity (non-money) stays bare; percent stays percent.
    fig = build_chart(data, 'product', 'value', 'Bar',
                      axis_label='Quantity')
    assert fig.layout.margin.l >= 118
    assert not any('₹' in str(t) for t in fig.layout.yaxis.ticktext)
    fig = build_chart(data, 'product', 'value', 'Bar',
                      axis_label='Profit margin %', value_format='percent',
                      currency='₹')
    assert all(str(t).endswith('%') for t in fig.layout.yaxis.ticktext)
    # Forecast axis gets the same margin + currency treatment.
    fc = pd.DataFrame({'month': ['2026-01', '2026-02', '2026-03'],
                       'actual': [1000000, 1200000, None],
                       'predicted': [None, 1200000, 1400000],
                       'lower': [None, 1200000, 1200000],
                       'upper': [None, 1200000, 1600000]})
    fig = build_chart(fc, 'month',
                      ['actual', 'predicted', 'lower', 'upper'], 'Line',
                      axis_label='Sales (INR)')
    assert fig.layout.margin.l >= 118
    assert all(str(t).startswith('₹') for t in fig.layout.yaxis.ticktext)

def test_insight_and_anomaly_money_numbers_carry_rupee():
    from src.analyzer import insights
    from src.customer_analytics import prioritized_insights
    from src.recommend import recommendations
    df = clean(make_sample_sales())
    text = ' '.join(insights(df) + bullet_insights(df)['wrong']
                    + bullet_insights(df)['actions'])
    assert '₹' in text
    assert not re.search(r'(added|Actual|vs trailing median) [0-9]', text)
    rec_text = ' '.join(r['evidence'] for r in recommendations(df))
    assert not re.search(r'added [0-9]', rec_text)
    prio = prioritized_insights(df)['table']
    evidence = ' '.join(prio['evidence'].astype(str)) if len(prio) else ''
    assert not re.search(r'Actual [0-9]', evidence)
    # HTML axis gutter is measured from ₹ tick labels.
    html = export_interactive_html(df).decode()
    assert 'axisW' in html and 'fmtAxis(v,chart)' in html

def test_x_labels_angle_and_table_currency():
    # Regression: Monitor/Headphones x labels touched horizontally;
    # anomaly/forecast table cells were bare numbers without ₹.
    from src.charts import build_chart
    data = pd.DataFrame({
        'product': ['Laptop', 'Tablet', 'Phone', 'Monitor', 'Headphones'],
        'value': [15400000, 12700000, 8215000, 4614000, 1103000]})
    fig = build_chart(data, 'product', 'value', 'Bar',
                      axis_label='Sales (INR)')
    assert fig.layout.xaxis.tickangle == -35
    assert fig.layout.margin.b >= 105
    assert fig.layout.xaxis.automargin
    # Few short labels stay horizontal (no needless angle).
    short = pd.DataFrame({'region': ['East', 'West', 'North'],
                          'value': [1, 2, 3]})
    fig2 = build_chart(short, 'region', 'value', 'Bar')
    assert fig2.layout.xaxis.tickangle == 0
    # Long multi-word labels wrap to two lines.
    long = pd.DataFrame({
        'cat': ['Enterprise Customer Success', 'Small Business'],
        'value': [10, 5]})
    fig3 = build_chart(long, 'cat', 'value', 'Bar')
    assert any('<br>' in str(t) for t in fig3.layout.xaxis.ticktext)
    # App table contract: currency + explicit money columns.
    src = Path('app.py').read_text()
    assert '2026-12-25 final-label-table-currency-fixes' in src
    assert 'money_columns=("predicted", "lower"' in src
    assert 'money_columns=("actual", "expected_median")' in src
    # HTML forecast + anomaly tables carry ₹ for money measures.
    html = export_interactive_html(clean(make_sample_sales())).decode()
    data_cfg, script = payload(html)
    assert data_cfg['config']['forecast']['currencySymbol'] == '₹'
    assert '(f.currencySymbol||"")+fmt(r.predicted)' in script
    assert 'measureMoney' in script and 'fmtCell(v,c,r)' in script
