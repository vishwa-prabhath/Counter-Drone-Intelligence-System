"""
Counter-Drone Intelligence Dashboard
Real-time simulation of multi-drone tracking, LSTM threat classification,
Kalman filter trajectory prediction, and threat alert feed.
"""

import sys
sys.path.insert(0, '/home/claude/drone_detection')

import numpy as np
import pandas as pd
import json, time
from collections import deque, defaultdict
import plotly.graph_objects as go
import dash
from dash import dcc, html, Input, Output, callback
import dash_bootstrap_components as dbc
import warnings
warnings.filterwarnings('ignore')

from tracker.kalman_tracker import MultiObjectTracker
from tracker.threat_engine   import ThreatEngine, ZONE_CENTER, ZONE_RADIUS, THREAT_COLORS

# ── Simulation state ────────────────────────────────────────
df_tracks = pd.read_parquet('/home/claude/drone_detection/data/tracks.parquet')
DEMO_TRACKS = ['hostile', 'hostile', 'friendly', 'friendly', 'bird', 'unknown']

mot          = MultiObjectTracker()
threat_eng   = ThreatEngine()
alert_log    = deque(maxlen=50)
frame_store  = {'frame': 0, 'active': {}}

# Pick one track of each demo type for live replay
demo_dfs = {}
for label in DEMO_TRACKS:
    tids = df_tracks[df_tracks['label'] == label]['track_id'].unique()
    tid  = np.random.choice(tids)
    demo_dfs[tid] = df_tracks[df_tracks['track_id'] == tid].sort_values('frame')

MAX_FRAME = max(df.shape[0] for df in demo_dfs.values())

# ── Dash app ────────────────────────────────────────────────
app = dash.Dash(
    __name__,
    external_stylesheets=[
        dbc.themes.CYBORG,
        'https://fonts.googleapis.com/css2?family=Share+Tech+Mono&family=Inter:wght@400;600&display=swap'
    ],
    suppress_callback_exceptions=True
)
app.title = 'Counter-Drone Intelligence System'

DARK_BG  = '#0D1117'
CARD_BG  = '#161B22'
BORDER   = '#30363D'
GREEN    = '#00FF88'
RED      = '#FF4444'
YELLOW   = '#FFD700'
BLUE     = '#58A6FF'
TEXT     = '#C9D1D9'

def badge(text, color):
    return html.Span(text, style={
        'background': color, 'color': '#000', 'fontSize': '11px',
        'fontWeight': '700', 'padding': '2px 8px', 'borderRadius': '4px',
        'fontFamily': 'Share Tech Mono, monospace', 'letterSpacing': '0.05em'
    })

def stat_box(label, value_id, color=GREEN):
    return html.Div([
        html.Div(label, style={'fontSize': '10px', 'color': '#8B949E',
                               'fontFamily': 'Share Tech Mono', 'letterSpacing': '0.1em'}),
        html.Div(id=value_id, children='—', style={
            'fontSize': '26px', 'fontWeight': '700', 'color': color,
            'fontFamily': 'Share Tech Mono', 'lineHeight': '1.2'
        })
    ], style={
        'background': CARD_BG, 'border': f'1px solid {BORDER}',
        'borderRadius': '8px', 'padding': '14px 16px', 'textAlign': 'center'
    })

app.layout = html.Div([
    # ── Header ──────────────────────────────────────────────
    html.Div([
        html.Div([
            html.Span('⬡ ', style={'color': GREEN, 'fontSize': '20px'}),
            html.Span('COUNTER-DRONE INTELLIGENCE SYSTEM',
                      style={'fontFamily': 'Share Tech Mono', 'fontSize': '16px',
                             'color': GREEN, 'letterSpacing': '0.12em'}),
        ]),
        html.Div([
            html.Span('● LIVE', style={'color': GREEN, 'fontSize': '12px',
                                        'fontFamily': 'Share Tech Mono'}),
            html.Span(' | LSTM + KALMAN FILTER + YOLOv8',
                      style={'color': '#8B949E', 'fontSize': '11px',
                             'fontFamily': 'Share Tech Mono', 'marginLeft': '8px'})
        ])
    ], style={
        'background': CARD_BG, 'padding': '14px 24px',
        'borderBottom': f'1px solid {GREEN}40',
        'display': 'flex', 'justifyContent': 'space-between', 'alignItems': 'center',
        'boxShadow': f'0 0 20px {GREEN}20'
    }),

    # ── KPI Row ──────────────────────────────────────────────
    dbc.Row([
        dbc.Col(stat_box('ACTIVE TRACKS',   'kpi-tracks',  GREEN),  md=2),
        dbc.Col(stat_box('HOSTILE',         'kpi-hostile', RED),    md=2),
        dbc.Col(stat_box('FRIENDLY',        'kpi-friendly',GREEN),  md=2),
        dbc.Col(stat_box('ZONE BREACHES',   'kpi-breach',  RED),    md=2),
        dbc.Col(stat_box('AVG CONFIDENCE',  'kpi-conf',    BLUE),   md=2),
        dbc.Col(stat_box('FRAME',           'kpi-frame',   YELLOW), md=2),
    ], className='g-2', style={'padding': '16px 20px 8px'}),

    # ── Main panels ──────────────────────────────────────────
    dbc.Row([
        # Radar / map
        dbc.Col([
            html.Div('TACTICAL RADAR — TRAJECTORY MAP', style={
                'fontFamily': 'Share Tech Mono', 'fontSize': '11px',
                'color': GREEN, 'letterSpacing': '0.1em', 'marginBottom': '8px'
            }),
            dcc.Graph(id='radar-plot', config={'displayModeBar': False},
                      style={'height': '520px'})
        ], md=7),

        # Right column
        dbc.Col([
            # LSTM confidence bars
            html.Div('LSTM THREAT CLASSIFICATION', style={
                'fontFamily': 'Share Tech Mono', 'fontSize': '11px',
                'color': GREEN, 'letterSpacing': '0.1em', 'marginBottom': '8px'
            }),
            dcc.Graph(id='confidence-plot', config={'displayModeBar': False},
                      style={'height': '230px'}),

            # Alert log
            html.Div('THREAT ALERT FEED', style={
                'fontFamily': 'Share Tech Mono', 'fontSize': '11px',
                'color': RED, 'letterSpacing': '0.1em',
                'marginTop': '16px', 'marginBottom': '8px'
            }),
            html.Div(id='alert-feed', style={
                'height': '240px', 'overflowY': 'auto',
                'background': CARD_BG, 'border': f'1px solid {BORDER}',
                'borderRadius': '8px', 'padding': '10px'
            })
        ], md=5),
    ], className='g-3', style={'padding': '0 20px'}),

    # ── Training metrics ─────────────────────────────────────
    dbc.Row([
        dbc.Col([
            html.Div('MODEL TRAINING HISTORY', style={
                'fontFamily': 'Share Tech Mono', 'fontSize': '11px',
                'color': BLUE, 'letterSpacing': '0.1em', 'marginBottom': '8px'
            }),
            dcc.Graph(id='training-plot', config={'displayModeBar': False},
                      style={'height': '200px'})
        ], md=6),
        dbc.Col([
            html.Div('DETECTION STATISTICS', style={
                'fontFamily': 'Share Tech Mono', 'fontSize': '11px',
                'color': BLUE, 'letterSpacing': '0.1em', 'marginBottom': '8px'
            }),
            dcc.Graph(id='stats-plot', config={'displayModeBar': False},
                      style={'height': '200px'})
        ], md=6),
    ], className='g-3', style={'padding': '12px 20px 20px'}),

    dcc.Interval(id='tick', interval=300, n_intervals=0),
    dcc.Store(id='sim-state', data={'frame': 0, 'breach_count': 0,
                                     'label_counts': {}, 'confidences': []}),
], style={'background': DARK_BG, 'minHeight': '100vh'})

# ── Simulation step ──────────────────────────────────────────
@app.callback(
    Output('sim-state',       'data'),
    Output('radar-plot',      'figure'),
    Output('confidence-plot', 'figure'),
    Output('alert-feed',      'children'),
    Output('training-plot',   'figure'),
    Output('stats-plot',      'figure'),
    Output('kpi-tracks',      'children'),
    Output('kpi-hostile',     'children'),
    Output('kpi-friendly',    'children'),
    Output('kpi-breach',      'children'),
    Output('kpi-conf',        'children'),
    Output('kpi-frame',       'children'),
    Input('tick', 'n_intervals'),
    Input('sim-state', 'data'),
)
def update(n, state):
    frame        = state['frame'] % MAX_FRAME
    breach_count = state['breach_count']
    label_counts = defaultdict(int, state.get('label_counts', {}))
    confidences  = state.get('confidences', [])

    # ── Advance simulation ───────────────────────────────────
    detections = []
    track_results = []

    for tid, tdf in demo_dfs.items():
        fi = frame % len(tdf)
        row = tdf.iloc[fi]
        detections.append({'x': row['x'], 'y': row['y'], 'conf': 0.9, 'class': row['label']})

    tracked = mot.update(detections)

    # Classify each track
    active_threats = {}
    for i, (tid_det, tdf) in enumerate(demo_dfs.items()):
        fi  = frame % len(tdf)
        row = tdf.iloc[fi]

        # Build track_data for threat engine
        ktrack = list(mot.trackers.values())[i] if i < len(mot.trackers) else None
        hist   = list(ktrack.history) if ktrack else []
        fore   = ktrack.forecast(20) if ktrack else []

        track_data = {
            'x': row['x'], 'y': row['y'],
            'vx': float(ktrack.x_state[2]) if ktrack else 0,
            'vy': float(ktrack.x_state[3]) if ktrack else 0,
            'altitude': row.get('altitude', 80),
            'history': hist, 'forecast': fore,
        }
        result = threat_eng.classify(tid_det, track_data)
        label_counts[result['label']] = label_counts.get(result['label'], 0) + 1
        confidences.append(result['confidence'])
        if len(confidences) > 200:
            confidences = confidences[-200:]

        if result['will_breach']:
            breach_count += 1
            alert_log.appendleft({
                'frame': frame, 'tid': tid_det,
                'label': result['label'],
                'conf': result['confidence'],
                'dist': result['dist_to_zone']
            })

        active_threats[tid_det] = {
            'x': row['x'], 'y': row['y'],
            'label': result['label'],
            'conf': result['confidence'],
            'probs': result['probs'],
            'color': result['color'],
            'threat_level': result['threat_level'],
            'history': hist,
            'forecast': fore,
            'track_id': tid_det
        }

    # ── Radar figure ─────────────────────────────────────────
    radar_fig = go.Figure()
    radar_fig.update_layout(
        paper_bgcolor=DARK_BG, plot_bgcolor='#0A1628',
        margin=dict(l=10, r=10, t=10, b=10),
        xaxis=dict(range=[0, 1000], showgrid=True, gridcolor='#1E3A5F',
                   zeroline=False, color=TEXT, showticklabels=False),
        yaxis=dict(range=[0, 1000], showgrid=True, gridcolor='#1E3A5F',
                   zeroline=False, color=TEXT, showticklabels=False,
                   scaleanchor='x', scaleratio=1),
        showlegend=True,
        legend=dict(bgcolor='rgba(0,0,0,0.5)', bordercolor=BORDER,
                    font=dict(color=TEXT, size=11, family='Share Tech Mono')),
    )

    # Protected zone
    theta = np.linspace(0, 2*np.pi, 60)
    cx, cy = ZONE_CENTER
    radar_fig.add_trace(go.Scatter(
        x=cx + ZONE_RADIUS * np.cos(theta),
        y=cy + ZONE_RADIUS * np.sin(theta),
        mode='lines', line=dict(color=RED, width=2, dash='dash'),
        name='Protected Zone', showlegend=True))
    radar_fig.add_trace(go.Scatter(
        x=[cx], y=[cy], mode='markers',
        marker=dict(symbol='star', size=16, color=RED),
        name='Asset', showlegend=False))

    # Range rings
    for r in [150, 300, 450]:
        radar_fig.add_trace(go.Scatter(
            x=cx + r * np.cos(theta), y=cy + r * np.sin(theta),
            mode='lines', line=dict(color='#1E3A5F', width=1),
            showlegend=False, hoverinfo='skip'))

    # Tracks
    for tid, t in active_threats.items():
        color = t['color']
        # History trail
        if len(t['history']) > 1:
            hx = [p[0] for p in t['history']]
            hy = [p[1] for p in t['history']]
            radar_fig.add_trace(go.Scatter(
                x=hx, y=hy, mode='lines',
                line=dict(color=color, width=1.5, dash='dot'),
                opacity=0.5, showlegend=False, hoverinfo='skip'))

        # Forecast
        if len(t['forecast']) > 1:
            fx = [p[0] for p in t['forecast']]
            fy = [p[1] for p in t['forecast']]
            radar_fig.add_trace(go.Scatter(
                x=fx, y=fy, mode='lines',
                line=dict(color=color, width=1, dash='dash'),
                opacity=0.35, showlegend=False, hoverinfo='skip'))

        # Current position
        sym = {'hostile': 'x', 'friendly': 'circle', 'bird': 'triangle-up', 'unknown': 'diamond'}
        radar_fig.add_trace(go.Scatter(
            x=[t['x']], y=[t['y']], mode='markers+text',
            marker=dict(symbol=sym.get(t['label'], 'circle'), size=14,
                        color=color, line=dict(width=2, color='white')),
            text=[f" T{tid}"], textposition='middle right',
            textfont=dict(color=color, size=10, family='Share Tech Mono'),
            name=f"{t['label'].upper()} ({t['conf']:.0%})",
            hovertemplate=f"Track {tid}<br>Class: {t['label']}<br>Conf: {t['conf']:.1%}<extra></extra>"))

    # ── Confidence bar chart ──────────────────────────────────
    if active_threats:
        track_ids  = [f"T{t['track_id']}" for t in active_threats.values()]
        conf_vals  = [t['conf'] for t in active_threats.values()]
        bar_colors = [t['color'] for t in active_threats.values()]
        labels     = [t['label'] for t in active_threats.values()]

        conf_fig = go.Figure(go.Bar(
            x=track_ids, y=conf_vals,
            marker_color=bar_colors, text=[f"{v:.0%}" for v in conf_vals],
            textposition='outside', textfont=dict(color=TEXT, size=11),
            customdata=labels,
            hovertemplate='%{customdata}<br>Conf: %{y:.1%}<extra></extra>'
        ))
        conf_fig.update_layout(
            paper_bgcolor=CARD_BG, plot_bgcolor=CARD_BG,
            margin=dict(l=20, r=10, t=10, b=30),
            yaxis=dict(range=[0, 1.15], tickformat='.0%', gridcolor=BORDER,
                       color=TEXT, showgrid=True),
            xaxis=dict(color=TEXT, tickfont=dict(family='Share Tech Mono')),
            font=dict(color=TEXT))
    else:
        conf_fig = go.Figure()
        conf_fig.update_layout(paper_bgcolor=CARD_BG, plot_bgcolor=CARD_BG)

    # ── Alert feed ────────────────────────────────────────────
    alert_items = []
    for a in list(alert_log)[:12]:
        col = THREAT_COLORS.get(a['label'], '#888')
        alert_items.append(html.Div([
            html.Span(f"F{a['frame']:04d} ", style={
                'color': '#8B949E', 'fontSize': '11px', 'fontFamily': 'Share Tech Mono'}),
            html.Span(f"TRK-{a['tid']} ", style={
                'color': YELLOW, 'fontSize': '11px', 'fontFamily': 'Share Tech Mono'}),
            html.Span(a['label'].upper(), style={
                'color': col, 'fontWeight': '700', 'fontSize': '11px',
                'fontFamily': 'Share Tech Mono'}),
            html.Span(f" {a['conf']:.0%} | dist:{a['dist']:.0f}m", style={
                'color': '#8B949E', 'fontSize': '11px', 'fontFamily': 'Share Tech Mono'}),
        ], style={'padding': '3px 0', 'borderBottom': f'1px solid {BORDER}'}))

    if not alert_items:
        alert_items = [html.Div('NO ALERTS', style={
            'color': GREEN, 'fontFamily': 'Share Tech Mono',
            'fontSize': '12px', 'textAlign': 'center', 'marginTop': '20px'})]

    # ── Training history ──────────────────────────────────────
    try:
        with open('/home/claude/drone_detection/models/history.json') as f:
            hist_data = json.load(f)
        epochs     = [h['epoch'] for h in hist_data]
        train_accs = [h['train_acc'] for h in hist_data]
        val_accs   = [h['val_acc'] for h in hist_data]
        train_fig = go.Figure([
            go.Scatter(x=epochs, y=train_accs, name='Train',
                       line=dict(color=BLUE, width=2), mode='lines'),
            go.Scatter(x=epochs, y=val_accs, name='Val',
                       line=dict(color=GREEN, width=2), mode='lines'),
        ])
        train_fig.update_layout(
            paper_bgcolor=CARD_BG, plot_bgcolor=CARD_BG,
            margin=dict(l=40, r=10, t=10, b=30),
            yaxis=dict(tickformat='.0%', gridcolor=BORDER, color=TEXT),
            xaxis=dict(title='Epoch', color=TEXT),
            legend=dict(bgcolor='rgba(0,0,0,0)', font=dict(color=TEXT, size=10)),
            font=dict(color=TEXT))
    except Exception:
        train_fig = go.Figure()
        train_fig.update_layout(paper_bgcolor=CARD_BG, plot_bgcolor=CARD_BG)

    # ── Stats donut ───────────────────────────────────────────
    lc = dict(label_counts)
    if lc:
        stats_fig = go.Figure(go.Pie(
            labels=[k.upper() for k in lc.keys()],
            values=list(lc.values()),
            hole=0.5,
            marker_colors=[THREAT_COLORS.get(k, '#888') for k in lc.keys()],
            textfont=dict(family='Share Tech Mono', size=11),
        ))
    else:
        stats_fig = go.Figure(go.Pie(labels=['NO DATA'], values=[1],
                                      hole=0.5, marker_colors=['#333']))
    stats_fig.update_layout(
        paper_bgcolor=CARD_BG, plot_bgcolor=CARD_BG,
        margin=dict(l=10, r=10, t=10, b=10),
        legend=dict(font=dict(color=TEXT, size=10, family='Share Tech Mono'),
                    bgcolor='rgba(0,0,0,0)'),
        font=dict(color=TEXT))

    # ── KPIs ─────────────────────────────────────────────────
    hostile_count  = label_counts.get('hostile', 0)
    friendly_count = label_counts.get('friendly', 0)
    avg_conf       = f"{np.mean(confidences):.0%}" if confidences else '—'

    new_state = {
        'frame': frame + 1,
        'breach_count': breach_count,
        'label_counts': dict(label_counts),
        'confidences': confidences
    }

    return (
        new_state, radar_fig, conf_fig, alert_items,
        train_fig, stats_fig,
        str(len(active_threats)),
        str(hostile_count),
        str(friendly_count),
        str(breach_count),
        avg_conf,
        str(frame),
    )

if __name__ == '__main__':
    import os
    port = int(os.environ.get('PORT', 8051))
    print(f"\n{'='*55}")
    print(f"COUNTER-DRONE DASHBOARD → http://127.0.0.1:{port}")
    print(f"{'='*55}\n")
    app.run(debug=False, host='0.0.0.0', port=port)
