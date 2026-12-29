"""Accessible CSS styling with Noto Sans Bengali typography for EduScribe."""

EDUSCRIBE_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Noto+Sans+Bengali:wght@400;500;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', 'Noto Sans Bengali', -apple-system, BlinkMacSystemFont, sans-serif;
}

.bn-text {
    font-family: 'Noto Sans Bengali', 'Inter', sans-serif;
    font-size: 1.04rem;
    line-height: 1.8;
    color: #0F172A;
}

.edu-hero {
    background: linear-gradient(135deg, #0F172A 0%, #1E3A8A 60%, #0F766E 100%);
    color: #FFFFFF;
    padding: 1.4rem 1.8rem;
    border-radius: 14px;
    margin-bottom: 1.2rem;
    box-shadow: 0 8px 24px rgba(15, 23, 42, 0.12);
}
.edu-hero h1 {
    margin: 0 0 0.25rem 0;
    font-size: 1.85rem;
    font-weight: 700;
    color: #FFFFFF;
    letter-spacing: -0.02em;
}
.edu-hero p {
    margin: 0;
    font-size: 0.96rem;
    color: #CBD5E1;
}

.edu-card {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 12px;
    padding: 1.15rem 1.3rem;
    margin-bottom: 0.85rem;
    box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
}
.edu-card-bn {
    background: #F0FDFA;
    border: 1px solid #99F6E4;
    border-left: 4px solid #0D9488;
    border-radius: 10px;
    padding: 1.05rem 1.25rem;
    margin-bottom: 0.85rem;
}
.edu-chip {
    display: inline-block;
    background: #EFF6FF;
    color: #1D4ED8;
    border: 1px solid #BFDBFE;
    border-radius: 999px;
    padding: 0.15rem 0.65rem;
    font-size: 0.78rem;
    font-weight: 600;
    margin: 0.15rem 0.25rem 0.15rem 0;
}
.edu-ts-badge {
    display: inline-block;
    background: #0F172A;
    color: #F8FAFC;
    border-radius: 6px;
    padding: 0.12rem 0.5rem;
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    font-size: 0.78rem;
    font-weight: 600;
}
.edu-score {
    display: inline-block;
    background: #ECFDF5;
    color: #047857;
    border: 1px solid #A7F3D0;
    border-radius: 6px;
    padding: 0.1rem 0.45rem;
    font-size: 0.75rem;
    font-weight: 600;
}
.edu-metric-box {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 10px;
    padding: 0.7rem 0.9rem;
    text-align: center;
}
.edu-metric-val {
    font-size: 1.25rem;
    font-weight: 700;
    color: #1E3A8A;
}
.edu-metric-lbl {
    font-size: 0.75rem;
    color: #64748B;
    text-transform: uppercase;
    letter-spacing: 0.04em;
}
@keyframes eduPulse {
    0% { opacity: 1.0; transform: scale(1.0); }
    50% { opacity: 0.35; transform: scale(1.2); }
    100% { opacity: 1.0; transform: scale(1.0); }
}
.live-badge {
    display: inline-flex;
    align-items: center;
    gap: 0.45rem;
    background: #FEF2F2;
    color: #B91C1C;
    border: 1px solid #FECACA;
    border-radius: 999px;
    padding: 0.22rem 0.75rem;
    font-size: 0.82rem;
    font-weight: 700;
}
.live-dot {
    width: 9px;
    height: 9px;
    border-radius: 50%;
    background: #DC2626;
    animation: eduPulse 1.2s infinite ease-in-out;
}
.provisional-text {
    color: #475569;
    font-style: italic;
    background: #F1F5F9;
    border-left: 3px solid #2563EB;
    padding: 0.55rem 0.85rem;
    border-radius: 6px;
    margin-top: 0.5rem;
}
.bookmark-pill {
    display: inline-block;
    background: #FFFBEB;
    color: #B45309;
    border: 1px solid #FDE68A;
    border-radius: 8px;
    padding: 0.25rem 0.65rem;
    font-size: 0.84rem;
    font-weight: 600;
    margin: 0.15rem 0.3rem 0.15rem 0;
}
</style>
"""