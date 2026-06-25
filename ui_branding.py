"""Visual assets and HTML snippets for the SKILL-Bridge Gradio UI."""

from __future__ import annotations

import html
from pathlib import Path
from urllib.parse import quote

ASSETS_DIR = Path(__file__).resolve().parent / "assets"


def _read_asset(name: str, fallback: str = "") -> str:
    path = ASSETS_DIR / name
    if path.exists():
        return path.read_text(encoding="utf-8")
    return fallback


LOGO_SVG = _read_asset("skill_bridge_logo.svg")
FAVICON_SVG = _read_asset("favicon.svg")

ICON_ESSENTIAL = """
<svg class="stat-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
  <path d="M9 12l2 2 4-4"/><circle cx="12" cy="12" r="9"/>
</svg>"""

ICON_OPTIONAL = """
<svg class="stat-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
  <circle cx="12" cy="12" r="9"/><path d="M12 8v8M8 12h8"/>
</svg>"""

ICON_RELATED = """
<svg class="stat-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
  <circle cx="9" cy="7" r="3"/><circle cx="17" cy="7" r="3"/>
  <path d="M4 20c0-3 2.5-5 5-5s5 2 5 5M14 20c0-2.5 2-4.5 4.5-4.5"/>
</svg>"""

ICON_TIME = """
<svg class="stat-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
  <circle cx="12" cy="12" r="9"/><path d="M12 7v5l3 2"/>
</svg>"""

ICON_TARGET = """
<svg class="step-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
  <circle cx="12" cy="12" r="8"/><circle cx="12" cy="12" r="3"/><path d="M12 2v3M12 19v3M2 12h3M19 12h3"/>
</svg>"""

ICON_GLOBE = """
<svg class="step-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
  <circle cx="12" cy="12" r="9"/><path d="M3 12h18M12 3c3 3.5 3 14.5 0 18M12 3c-3 3.5-3 14.5 0 18"/>
</svg>"""

ICON_EDIT = """
<svg class="step-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
  <path d="M4 20h4l10-10-4-4L4 16v4z"/><path d="M13 6l4 4"/>
</svg>"""

ICON_EMPTY = """
<svg class="illus-icon" viewBox="0 0 80 80" fill="none">
  <rect x="12" y="16" width="56" height="48" rx="8" fill="#fff7ed" stroke="#fdba74" stroke-width="2"/>
  <path d="M24 36h32M24 44h22M24 52h28" stroke="#fb923c" stroke-width="3" stroke-linecap="round"/>
  <circle cx="58" cy="24" r="10" fill="#dbeafe" stroke="#3b82f6" stroke-width="2"/>
  <path d="M54 24l3 3 6-6" stroke="#2563eb" stroke-width="2" stroke-linecap="round"/>
</svg>"""

ICON_LOADING = """
<svg class="illus-spin" viewBox="0 0 64 64" fill="none">
  <circle cx="32" cy="32" r="24" stroke="#fed7aa" stroke-width="6"/>
  <path d="M32 8a24 24 0 0 1 24 24" stroke="#ea580c" stroke-width="6" stroke-linecap="round"/>
</svg>"""


def favicon_head_tag() -> str:
    svg_min = " ".join(FAVICON_SVG.split())
    return f'<link rel="icon" type="image/svg+xml" href="data:image/svg+xml,{quote(svg_min)}"/>'


def hero_html(hf_model_url: str) -> str:
    return f"""
<div class="hero">
  <div class="hero-brand">
    <div class="hero-logo">{LOGO_SVG}</div>
    <div class="hero-text">
      <h1>SKILL-Bridge</h1>
      <p class="tagline">ESCO skill profiles in seconds</p>
    </div>
  </div>
  <div class="badge-row">
    <span class="badge badge-lang">🇬🇧 EN</span>
    <span class="badge badge-lang">🇫🇷 FR</span>
    <span class="badge badge-lang">🇸🇦 AR</span>
    <span class="badge badge-esco">ESCO v1.2.1</span>
    <span class="badge badge-ai">AI-powered</span>
  </div>
  <div class="feature-row">
    <div class="feature-card">
      <span class="feature-emoji">🎯</span>
      <strong>Career paths</strong>
      <span>Map goals to skills</span>
    </div>
    <div class="feature-card">
      <span class="feature-emoji">💼</span>
      <strong>Hiring profiles</strong>
      <span>Essential &amp; optional skills</span>
    </div>
    <div class="feature-card">
      <span class="feature-emoji">🎓</span>
      <strong>Education</strong>
      <span>Degrees &amp; modules</span>
    </div>
  </div>
  <p class="sub">
    Multilingual labour-market skill profiling ·
    <a href="{html.escape(hf_model_url)}" target="_blank" rel="noopener">Model on Hugging Face ↗</a>
  </p>
</div>
"""


def step_header(title: str, icon_svg: str) -> str:
    return f"""
<div class="step-header">
  <span class="step-icon-wrap">{icon_svg}</span>
  <span class="step-title">{html.escape(title)}</span>
</div>
"""


def status_banner_html(message: str, *, online: bool = True) -> str:
    state = "online" if online else "offline"
    label = "System ready" if online else "Limited mode"
    return f"""
<div class="status-banner status-{state}">
  <span class="status-dot"></span>
  <strong>{label}</strong>
  <span class="status-msg">{html.escape(message)}</span>
</div>
"""


def empty_state_html() -> str:
    return f"""
<div class="empty-state">
  {ICON_EMPTY}
  <h3>Your skill profile will appear here</h3>
  <p>Describe a role, job posting, degree, or course — then click <strong>Generate profile</strong>.</p>
</div>
"""


def loading_state_html() -> str:
    return f"""
<div class="loading-state">
  {ICON_LOADING}
  <h3>Analyzing your profile…</h3>
  <p>Identifying essential skills, optional skills, and related occupations.</p>
</div>
"""


def stat_card_html(css_class: str, icon_svg: str, value: str, label: str) -> str:
    return f"""
<div class="stat-card {css_class}">
  <div class="stat-icon-wrap">{icon_svg}</div>
  <div class="num">{html.escape(str(value))}</div>
  <div class="lbl">{html.escape(label)}</div>
</div>
"""
