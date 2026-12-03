"""CSS Theme definitions and styles for Credit Card Fraud Detection UI."""

DARK_THEME_CSS = """
:root {
    --bg-app: #050811;
    --bg-gradient: radial-gradient(circle at 15% 10%, rgba(99, 102, 241, 0.14) 0%, transparent 45%),
                   radial-gradient(circle at 85% 80%, rgba(6, 182, 212, 0.09) 0%, transparent 45%),
                   #050811;
    --bg-sidebar: #070B14;
    --card-bg: rgba(15, 23, 42, 0.78);
    --card-border: rgba(255, 255, 255, 0.09);
    --card-border-hover: rgba(99, 102, 241, 0.45);
    --card-shadow: 0 10px 30px -10px rgba(0, 0, 0, 0.65);
    --card-shadow-hover: 0 16px 36px -6px rgba(0, 0, 0, 0.8);
    --box-subtle-bg: rgba(15, 23, 42, 0.65);
    --box-subtle-border: rgba(255, 255, 255, 0.07);

    --text-primary: #F8FAFC;
    --text-secondary: #CBD5E1;
    --text-muted: #94A3B8;
    --text-dim: #64748B;

    --primary-cyan: #06B6D4;
    --primary-blue: #3B82F6;
    --accent-indigo: #6366F1;
    --accent-purple: #8B5CF6;
    --success-emerald: #10B981;
    --warning-amber: #F59E0B;
    --danger-rose: #EF4444;

    --hero-bg: linear-gradient(135deg, rgba(30, 27, 75, 0.85) 0%, rgba(15, 23, 42, 0.95) 50%, rgba(8, 47, 73, 0.75) 100%);
    --hero-border: rgba(99, 102, 241, 0.35);
    --hero-shadow: 0 12px 35px -8px rgba(99, 102, 241, 0.28);
    --hero-title-gradient: linear-gradient(90deg, #FFFFFF 0%, #E2E8F0 60%, #38BDF8 100%);
    --hero-threshold-bg: rgba(15, 23, 42, 0.65);

    --kpi-card-bg: rgba(15, 23, 42, 0.85);
    --kpi-val-color: #F8FAFC;
    --model-pill-bg: rgba(30, 41, 59, 0.8);
    --model-pill-border: rgba(255, 255, 255, 0.08);
    --model-pill-val: #FFFFFF;

    --verdict-fraud-bg: linear-gradient(135deg, rgba(153, 27, 27, 0.42) 0%, rgba(26, 12, 19, 0.85) 100%);
    --verdict-fraud-border: rgba(239, 68, 68, 0.55);
    --verdict-fraud-shadow: 0 0 35px -5px rgba(239, 68, 68, 0.35);
    --verdict-fraud-title: #F87171;
    --verdict-fraud-sub: #FCA5A5;

    --verdict-safe-bg: linear-gradient(135deg, rgba(6, 78, 59, 0.42) 0%, rgba(8, 24, 25, 0.85) 100%);
    --verdict-safe-border: rgba(16, 185, 129, 0.55);
    --verdict-safe-shadow: 0 0 35px -5px rgba(16, 185, 129, 0.3);
    --verdict-safe-title: #34D399;
    --verdict-safe-sub: #A7F3D0;

    --tab-inactive-color: #94A3B8;
    --tab-active-color: #38BDF8;
    --tab-border-active: #38BDF8;

    --scrollbar-track: #0A0E1A;
    --scrollbar-thumb: #1E293B;
    --scrollbar-thumb-hover: #334155;

    --input-bg: rgba(15, 23, 42, 0.8);
    --input-border: rgba(255, 255, 255, 0.12);
    --input-text: #F8FAFC;
    --border-divider: rgba(255, 255, 255, 0.08);
}
"""

LIGHT_THEME_CSS = """
:root {
    --bg-app: #F8FAFC;
    --bg-gradient: radial-gradient(circle at 12% 10%, rgba(99, 102, 241, 0.06) 0%, transparent 45%),
                   radial-gradient(circle at 88% 85%, rgba(6, 182, 212, 0.05) 0%, transparent 45%),
                   #F8FAFC;
    --bg-sidebar: #FFFFFF;
    --card-bg: #FFFFFF;
    --card-border: #E2E8F0;
    --card-border-hover: #93C5FD;
    --card-shadow: 0 4px 20px -2px rgba(15, 23, 42, 0.06), 0 2px 6px -1px rgba(15, 23, 42, 0.03);
    --card-shadow-hover: 0 10px 25px -3px rgba(15, 23, 42, 0.1), 0 4px 10px -2px rgba(59, 130, 246, 0.12);
    --box-subtle-bg: #F8FAFC;
    --box-subtle-border: #E2E8F0;

    --text-primary: #0F172A;
    --text-secondary: #334155;
    --text-muted: #64748B;
    --text-dim: #94A3B8;

    --primary-cyan: #0284C7;
    --primary-blue: #2563EB;
    --accent-indigo: #4F46E5;
    --accent-purple: #7C3AED;
    --success-emerald: #059669;
    --warning-amber: #D97706;
    --danger-rose: #DC2626;

    --hero-bg: linear-gradient(135deg, #EEF2FF 0%, #FFFFFF 50%, #F0F9FF 100%);
    --hero-border: rgba(99, 102, 241, 0.22);
    --hero-shadow: 0 10px 28px -6px rgba(99, 102, 241, 0.12);
    --hero-title-gradient: linear-gradient(90deg, #0F172A 0%, #1E3A8A 65%, #0284C7 100%);
    --hero-threshold-bg: #FFFFFF;

    --kpi-card-bg: #FFFFFF;
    --kpi-val-color: #0F172A;
    --model-pill-bg: #FFFFFF;
    --model-pill-border: #E2E8F0;
    --model-pill-val: #0F172A;

    --verdict-fraud-bg: linear-gradient(135deg, #FEF2F2 0%, #FEE2E2 100%);
    --verdict-fraud-border: #FCA5A5;
    --verdict-fraud-shadow: 0 8px 24px -4px rgba(239, 68, 68, 0.18);
    --verdict-fraud-title: #DC2626;
    --verdict-fraud-sub: #991B1B;

    --verdict-safe-bg: linear-gradient(135deg, #F0FDF4 0%, #DCFCE7 100%);
    --verdict-safe-border: #86EFAC;
    --verdict-safe-shadow: 0 8px 24px -4px rgba(16, 185, 129, 0.18);
    --verdict-safe-title: #15803D;
    --verdict-safe-sub: #166534;

    --tab-inactive-color: #64748B;
    --tab-active-color: #2563EB;
    --tab-border-active: #2563EB;

    --scrollbar-track: #F1F5F9;
    --scrollbar-thumb: #CBD5E1;
    --scrollbar-thumb-hover: #94A3B8;

    --input-bg: #FFFFFF;
    --input-border: #CBD5E1;
    --input-text: #0F172A;
    --border-divider: #E2E8F0;
}
"""

BASE_CSS = """
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@300;400;500;600;700;800&family=JetBrains+Mono:wght@400;500;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
}

code, .mono {
    font-family: 'JetBrains Mono', monospace !important;
}

.stApp {
    background: var(--bg-gradient);
    color: var(--text-primary);
}

h1, h2, h3, h4, h5, h6 {
    color: var(--text-primary) !important;
    font-family: 'Plus Jakarta Sans', sans-serif !important;
}

p, span, label, div[data-testid="stMarkdownContainer"] {
    color: var(--text-secondary);
}

div[data-testid="stMarkdownContainer"] p {
    color: var(--text-secondary);
}

.sentinel-card {
    background: var(--card-bg);
    border: 1px solid var(--card-border);
    border-radius: 16px;
    padding: 22px 24px;
    backdrop-filter: blur(16px);
    -webkit-backdrop-filter: blur(16px);
    box-shadow: var(--card-shadow);
    margin-bottom: 20px;
    transition: all 0.25s ease;
}

.sentinel-card:hover {
    border-color: var(--card-border-hover);
    box-shadow: var(--card-shadow-hover);
}

.hero-container {
    background: var(--hero-bg);
    border: 1px solid var(--hero-border);
    border-radius: 18px;
    padding: 24px 30px;
    margin-bottom: 24px;
    box-shadow: var(--hero-shadow);
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 16px;
}

.hero-title {
    font-size: 1.85rem;
    font-weight: 800;
    letter-spacing: -0.02em;
    background: var(--hero-title-gradient);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin: 0;
    line-height: 1.2;
}

.hero-subtitle {
    color: var(--text-muted);
    font-size: 0.92rem;
    margin-top: 6px;
    font-weight: 400;
}

.hero-stat-box {
    text-align: right;
    background: var(--hero-threshold-bg);
    padding: 10px 18px;
    border-radius: 12px;
    border: 1px solid var(--card-border);
    box-shadow: var(--card-shadow);
}

.badge-pill {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 5px 12px;
    border-radius: 9999px;
    font-size: 0.75rem;
    font-weight: 600;
    letter-spacing: 0.03em;
    text-transform: uppercase;
    border: 1px solid transparent;
}

.badge-online {
    background: rgba(16, 185, 129, 0.15);
    color: #10B981;
    border-color: rgba(16, 185, 129, 0.3);
}

.badge-neural {
    background: rgba(99, 102, 241, 0.18);
    color: #818CF8;
    border-color: rgba(99, 102, 241, 0.35);
}

.badge-cyan {
    background: rgba(6, 182, 212, 0.15);
    color: #06B6D4;
    border-color: rgba(6, 182, 212, 0.3);
}

.badge-danger {
    background: rgba(239, 68, 68, 0.2);
    color: #EF4444;
    border-color: rgba(239, 68, 68, 0.4);
}

.badge-warning {
    background: rgba(245, 158, 11, 0.2);
    color: #F59E0B;
    border-color: rgba(245, 158, 11, 0.4);
}

.badge-info {
    background: rgba(59, 130, 246, 0.2);
    color: #3B82F6;
    border-color: rgba(59, 130, 246, 0.4);
}

.pulse-dot {
    width: 8px;
    height: 8px;
    border-radius: 50%;
    background-color: #10B981;
    display: inline-block;
    box-shadow: 0 0 0 rgba(16, 185, 129, 0.7);
    animation: pulse 1.8s infinite;
}

@keyframes pulse {
    0% { transform: scale(0.95); box-shadow: 0 0 0 0 rgba(16, 185, 129, 0.7); }
    70% { transform: scale(1); box-shadow: 0 0 0 8px rgba(16, 185, 129, 0); }
    100% { transform: scale(0.95); box-shadow: 0 0 0 0 rgba(16, 185, 129, 0); }
}

.kpi-container {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(210px, 1fr));
    gap: 16px;
    margin-bottom: 24px;
}

.kpi-card {
    background: var(--kpi-card-bg);
    border: 1px solid var(--card-border);
    border-radius: 14px;
    padding: 18px 20px;
    position: relative;
    overflow: hidden;
    backdrop-filter: blur(12px);
    box-shadow: var(--card-shadow);
    transition: transform 0.2s ease, border-color 0.2s ease, box-shadow 0.2s ease;
}

.kpi-card:hover {
    transform: translateY(-2px);
    border-color: var(--card-border-hover);
    box-shadow: var(--card-shadow-hover);
}

.kpi-card::before {
    content: '';
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 3px;
    background: linear-gradient(90deg, #6366F1, #06B6D4);
}

.kpi-card.danger::before {
    background: linear-gradient(90deg, #EF4444, #F59E0B);
}

.kpi-card.success::before {
    background: linear-gradient(90deg, #10B981, #06B6D4);
}

.kpi-label {
    font-size: 0.78rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: var(--text-muted);
    display: flex;
    align-items: center;
    gap: 6px;
}

.kpi-value {
    font-size: 1.85rem;
    font-weight: 800;
    letter-spacing: -0.02em;
    color: var(--kpi-val-color);
    margin: 8px 0 4px 0;
    font-family: 'JetBrains Mono', monospace;
}

.kpi-subtext {
    font-size: 0.78rem;
    color: var(--text-dim);
    font-weight: 500;
}

.verdict-fraud {
    background: var(--verdict-fraud-bg);
    border: 1px solid var(--verdict-fraud-border);
    box-shadow: var(--verdict-fraud-shadow);
    border-radius: 16px;
    padding: 24px;
    margin: 16px 0;
}

.verdict-fraud-title {
    color: var(--verdict-fraud-title);
    margin: 10px 0 4px 0;
    font-size: 1.8rem;
    font-weight: 800;
}

.verdict-fraud-sub {
    color: var(--verdict-fraud-sub);
    font-size: 0.92rem;
}

.verdict-safe {
    background: var(--verdict-safe-bg);
    border: 1px solid var(--verdict-safe-border);
    box-shadow: var(--verdict-safe-shadow);
    border-radius: 16px;
    padding: 24px;
    margin: 16px 0;
}

.verdict-safe-title {
    color: var(--verdict-safe-title);
    margin: 10px 0 4px 0;
    font-size: 1.8rem;
    font-weight: 800;
}

.verdict-safe-sub {
    color: var(--verdict-safe-sub);
    font-size: 0.92rem;
}

.model-pill-score {
    background: var(--model-pill-bg);
    border: 1px solid var(--model-pill-border);
    border-radius: 12px;
    padding: 14px;
    text-align: center;
    box-shadow: var(--card-shadow);
    transition: transform 0.2s ease;
}

.model-pill-score:hover {
    transform: translateY(-2px);
}

.model-pill-val {
    font-size: 1.3rem;
    font-weight: 800;
    color: var(--model-pill-val);
    font-family: 'JetBrains Mono', monospace;
    margin: 4px 0;
}

section[data-testid="stSidebar"] {
    background-color: var(--bg-sidebar) !important;
    border-right: 1px solid var(--border-divider) !important;
}

section[data-testid="stSidebar"] label,
section[data-testid="stSidebar"] .stMarkdown p {
    color: var(--text-secondary);
}

div[data-testid="stTabs"] button[role="tab"] {
    font-weight: 600;
    font-size: 0.95rem;
    padding: 10px 18px;
    border-radius: 8px;
    transition: all 0.2s ease;
    color: var(--tab-inactive-color) !important;
}

div[data-testid="stTabs"] button[aria-selected="true"] {
    color: var(--tab-active-color) !important;
    border-bottom: 2px solid var(--tab-border-active) !important;
}

div[data-baseweb="input"] {
    background-color: var(--input-bg) !important;
    border-color: var(--input-border) !important;
}

div[data-baseweb="input"] input {
    color: var(--input-text) !important;
}

div[data-testid="stExpander"] {
    background: var(--card-bg) !important;
    border: 1px solid var(--card-border) !important;
    border-radius: 12px !important;
    box-shadow: var(--card-shadow);
}

.arch-stage-card {
    background: var(--box-subtle-bg);
    padding: 14px;
    border-radius: 12px;
    border: 1px solid var(--box-subtle-border);
    box-shadow: var(--card-shadow);
    transition: transform 0.2s ease;
}

.arch-stage-card:hover {
    transform: translateY(-2px);
}

::-webkit-scrollbar {
    width: 6px;
    height: 6px;
}
::-webkit-scrollbar-track {
    background: var(--scrollbar-track);
}
::-webkit-scrollbar-thumb {
    background: var(--scrollbar-thumb);
    border-radius: 4px;
}
::-webkit-scrollbar-thumb:hover {
    background: var(--scrollbar-thumb-hover);
}
"""


def get_full_css(is_dark: bool = True) -> str:
    """Returns the combined CSS stylesheet for the requested theme."""
    theme_vars = DARK_THEME_CSS if is_dark else LIGHT_THEME_CSS
    return f"<style>\n{theme_vars}\n{BASE_CSS}\n</style>"
