"""Stitch 'Bridge Systems' design tokens and HTML for SKILL-Bridge Gradio UI."""

from __future__ import annotations

import html
from pathlib import Path

STITCH = {
    "background": "#f8f9ff",
    "surface": "#ffffff",
    "surface_container": "#e5eeff",
    "surface_container_low": "#eff4ff",
    "surface_container_high": "#dce9ff",
    "on_surface": "#0b1c30",
    "on_surface_variant": "#45464d",
    "outline_variant": "#c6c6cd",
    "primary": "#0b1c30",
    "secondary": "#006591",
    "secondary_container": "#39b8fd",
    "tertiary_container": "#00201c",
    "tertiary_accent": "#4fdbc8",
    "tertiary_fixed": "#71f8e4",
}

DETAIL_LEVEL_MAP = {
    "Brief": 768,
    "Standard": 1024,
    "Comprehensive": 1536,
}

DETAIL_LEVEL_REVERSE = {v: k for k, v in DETAIL_LEVEL_MAP.items()}

LANGUAGE_STITCH = {
    "en": "English",
    "fr": "French",
    "ar": "Arabic",
    "mixed": "Mixed",
}

LANGUAGE_CODE = {v: k for k, v in LANGUAGE_STITCH.items()}

INPUT_TYPE_STITCH = {
    "target_occupation": "Career Goal",
    "job_title": "Job Posting",
    "degree": "Degree",
    "module": "Course",
}


def stitch_head_html() -> str:
    return """
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap" rel="stylesheet"/>
<link href="https://fonts.googleapis.com/css2?family=Material+Symbols+Outlined:opsz,wght,FILL,GRAD@24,400,0,0&display=swap" rel="stylesheet"/>
"""


def stitch_css(extra_bg_url: str | None = None) -> str:
    bg_layer = f"""
html, body, gradio-app {{
  background-color: {STITCH["background"]} !important;
  font-family: Inter, system-ui, sans-serif !important;
  color: {STITCH["on_surface"]} !important;
}}
"""
    if extra_bg_url:
        bg_layer = f"""
html, body, gradio-app {{
  background:
    linear-gradient(180deg, rgba(248, 249, 255, 0.94), rgba(248, 249, 255, 0.97)),
    url("{extra_bg_url}") center center / cover no-repeat fixed !important;
  font-family: Inter, system-ui, sans-serif !important;
  color: {STITCH["on_surface"]} !important;
  min-height: 100vh;
}}
"""
    return bg_layer + f"""
.gradio-container {{
  max-width: 1280px !important;
  margin: 0 auto !important;
  background: transparent !important;
}}
.main, .contain, .app {{ background: transparent !important; }}
.material-symbols-outlined {{
  font-family: 'Material Symbols Outlined';
  font-weight: normal;
  font-style: normal;
  font-size: 20px;
  line-height: 1;
  letter-spacing: normal;
  vertical-align: middle;
}}
.stitch-nav {{
  background: {STITCH["surface"]};
  border-bottom: 1px solid {STITCH["outline_variant"]};
  padding: 0 24px;
  height: 64px;
  display: flex;
  align-items: center;
  justify-content: space-between;
  margin: -8px -8px 20px -8px;
  border-radius: 0;
}}
.stitch-nav-brand {{
  font-size: 20px;
  font-weight: 700;
  color: {STITCH["primary"]};
}}
.stitch-nav-links {{
  display: flex;
  gap: 24px;
  font-size: 14px;
  color: {STITCH["on_surface_variant"]};
}}
.stitch-page-title {{
  margin-bottom: 20px;
}}
.stitch-page-title h1 {{
  font-size: clamp(28px, 4vw, 42px);
  font-weight: 700;
  letter-spacing: -0.02em;
  margin: 0 0 8px;
  color: {STITCH["primary"]};
}}
.stitch-page-title p {{
  font-size: 18px;
  color: {STITCH["on_surface_variant"]};
  margin: 0;
  line-height: 1.6;
}}
.stitch-card {{
  background: {STITCH["surface"]} !important;
  border: 1px solid {STITCH["outline_variant"]} !important;
  border-radius: 8px !important;
  padding: 24px !important;
  box-shadow: 0 1px 2px rgba(11, 28, 48, 0.04) !important;
}}
.stitch-label {{
  display: block;
  font-size: 12px;
  font-weight: 600;
  text-transform: uppercase;
  letter-spacing: 0.04em;
  color: {STITCH["on_surface_variant"]};
  margin-bottom: 8px;
}}
.stitch-label-plain {{
  display: block;
  font-size: 12px;
  font-weight: 600;
  color: {STITCH["on_surface"]};
  margin-bottom: 8px;
}}
.stitch-footer {{
  margin-top: 32px;
  padding: 24px;
  border-top: 1px solid {STITCH["outline_variant"]};
  background: {STITCH["surface_container_low"]};
  display: flex;
  flex-wrap: wrap;
  justify-content: space-between;
  gap: 16px;
  font-size: 14px;
  color: {STITCH["on_surface_variant"]};
}}
.stitch-footer-brand {{ font-weight: 600; color: {STITCH["primary"]}; }}
.stitch-footer-links {{ display: flex; gap: 24px; flex-wrap: wrap; }}
.stitch-footer-links a {{ color: {STITCH["on_surface_variant"]}; text-decoration: none; }}
.stitch-empty {{
  min-height: 420px;
  display: flex;
  flex-direction: column;
  align-items: center;
  justify-content: center;
  text-align: center;
  background: {STITCH["surface_container_low"]};
  border: 1px dashed {STITCH["outline_variant"]};
  border-radius: 8px;
  padding: 32px;
  position: relative;
  overflow: hidden;
}}
.stitch-empty-icon {{
  width: 96px;
  height: 96px;
  border-radius: 50%;
  background: {STITCH["surface_container_high"]};
  border: 1px solid {STITCH["outline_variant"]};
  display: flex;
  align-items: center;
  justify-content: center;
  margin-bottom: 20px;
}}
.stitch-empty h3 {{
  font-size: 20px;
  font-weight: 600;
  margin: 0 0 8px;
  color: {STITCH["primary"]};
}}
.stitch-empty p {{
  font-size: 16px;
  color: {STITCH["on_surface_variant"]};
  max-width: 320px;
  margin: 0 0 24px;
  line-height: 1.5;
}}
.stitch-skeleton {{
  width: 100%;
  max-width: 320px;
  opacity: 0.45;
  display: flex;
  flex-direction: column;
  gap: 12px;
}}
.stitch-skeleton-bar {{
  height: 32px;
  background: {STITCH["surface_container_high"]};
  border-radius: 4px;
}}
.stitch-skeleton-chips {{
  display: flex;
  gap: 8px;
  justify-content: center;
  flex-wrap: wrap;
}}
.stitch-skeleton-chip {{
  height: 24px;
  width: 64px;
  background: {STITCH["surface_container_high"]};
  border-radius: 999px;
}}
.stitch-loading-card {{
  text-align: center;
  padding: 32px 24px;
  background: {STITCH["surface"]};
  border: 1px solid {STITCH["outline_variant"]};
  border-radius: 8px;
  box-shadow: 0 4px 12px rgba(0, 101, 145, 0.08);
  position: relative;
  overflow: hidden;
}}
.stitch-loading-card::before {{
  content: "";
  position: absolute;
  top: 0; left: 0; right: 0;
  height: 4px;
  background: linear-gradient(90deg, {STITCH["tertiary_accent"]}, {STITCH["secondary_container"]});
}}
.stitch-loader {{
  width: 64px;
  height: 64px;
  border: 4px solid {STITCH["surface_container"]};
  border-top-color: {STITCH["secondary"]};
  border-radius: 50%;
  animation: stitch-spin 1s linear infinite;
  margin: 0 auto 20px;
}}
@keyframes stitch-spin {{ to {{ transform: rotate(360deg); }} }}
.stitch-loading-card h3 {{
  font-size: 20px;
  font-weight: 600;
  margin: 0 0 8px;
  animation: stitch-pulse 2s ease-in-out infinite;
}}
@keyframes stitch-pulse {{
  0%, 100% {{ opacity: 1; }}
  50% {{ opacity: 0.55; }}
}}
.stitch-tip-box {{
  margin-top: 20px;
  text-align: left;
  background: {STITCH["surface_container_low"]};
  border: 1px solid {STITCH["outline_variant"]};
  border-radius: 8px;
  padding: 16px;
  font-size: 14px;
  color: {STITCH["on_surface"]};
}}
.stitch-progress-track {{
  margin-top: 20px;
  height: 8px;
  background: {STITCH["surface_container"]};
  border-radius: 999px;
  overflow: hidden;
}}
.stitch-progress-fill {{
  height: 100%;
  background: linear-gradient(90deg, {STITCH["secondary"]}, {STITCH["tertiary_container"]});
  border-radius: 999px;
  transition: width 0.4s ease;
}}
.stitch-profile-header {{
  background: {STITCH["surface"]};
  border: 1px solid {STITCH["outline_variant"]};
  border-radius: 8px;
  padding: 24px;
  margin-bottom: 20px;
  position: relative;
  overflow: hidden;
  box-shadow: 0 1px 2px rgba(11, 28, 48, 0.04);
}}
.stitch-profile-header::before {{
  content: "";
  position: absolute;
  top: 0; left: 0; right: 0;
  height: 4px;
  background: linear-gradient(90deg, {STITCH["secondary_container"]}, {STITCH["tertiary_accent"]});
}}
.stitch-profile-title {{
  font-size: clamp(22px, 3vw, 28px);
  font-weight: 600;
  margin: 0 0 4px;
  color: {STITCH["on_surface"]};
}}
.stitch-profile-sub {{
  font-size: 16px;
  color: {STITCH["on_surface_variant"]};
  display: flex;
  align-items: center;
  gap: 6px;
  margin-bottom: 16px;
}}
.stitch-stats-row {{
  display: flex;
  flex-wrap: wrap;
  gap: 16px;
  background: {STITCH["surface_container"]};
  border: 1px solid {STITCH["outline_variant"]};
  border-radius: 8px;
  padding: 16px;
}}
.stitch-stat-num {{
  font-size: 24px;
  font-weight: 600;
  color: {STITCH["primary"]};
  line-height: 1.1;
}}
.stitch-stat-lbl {{
  font-size: 12px;
  font-weight: 600;
  color: {STITCH["on_surface_variant"]};
}}
.stitch-timer-pill {{
  display: inline-flex;
  align-items: center;
  gap: 6px;
  margin-top: 12px;
  padding: 4px 12px;
  border-radius: 999px;
  border: 1px solid {STITCH["outline_variant"]};
  background: {STITCH["background"]};
  font-size: 12px;
  color: {STITCH["on_surface_variant"]};
}}
.stitch-bento {{
  display: grid;
  grid-template-columns: 1fr;
  gap: 20px;
}}
@media (min-width: 960px) {{
  .stitch-bento {{ grid-template-columns: 2fr 1fr; }}
}}
.stitch-panel {{
  background: {STITCH["surface"]};
  border: 1px solid {STITCH["outline_variant"]};
  border-radius: 8px;
  overflow: hidden;
  box-shadow: 0 1px 2px rgba(11, 28, 48, 0.04);
}}
.stitch-panel-head {{
  padding: 16px;
  border-bottom: 1px solid {STITCH["outline_variant"]};
  display: flex;
  justify-content: space-between;
  align-items: center;
  background: {STITCH["background"]};
}}
.stitch-panel-head h2 {{
  font-size: 18px;
  font-weight: 600;
  margin: 0;
  display: flex;
  align-items: center;
  gap: 8px;
}}
.stitch-panel-body {{ padding: 16px; background: {STITCH["background"]}; }}
.stitch-chip {{
  display: inline-flex;
  align-items: center;
  gap: 4px;
  padding: 6px 12px;
  background: {STITCH["surface"]};
  border: 1px solid {STITCH["outline_variant"]};
  border-radius: 4px;
  font-size: 14px;
  font-weight: 500;
  color: {STITCH["on_surface"]};
  box-shadow: 0 1px 1px rgba(11, 28, 48, 0.03);
}}
.stitch-chip-essential {{
  border-left: 2px solid {STITCH["tertiary_accent"]};
}}
.stitch-chip-optional {{
  color: {STITCH["on_surface_variant"]};
}}
.stitch-chip-grid {{
  display: flex;
  flex-wrap: wrap;
  gap: 8px;
}}
.stitch-bar-row {{ margin-bottom: 12px; }}
.stitch-bar-label {{
  display: flex;
  justify-content: space-between;
  font-size: 12px;
  font-weight: 600;
  margin-bottom: 4px;
}}
.stitch-bar-track {{
  height: 8px;
  background: {STITCH["surface_container"]};
  border-radius: 999px;
  overflow: hidden;
}}
.stitch-bar-fill {{ height: 100%; border-radius: 999px; }}
.stitch-bar-digital {{ background: {STITCH["secondary_container"]}; }}
.stitch-bar-transversal {{ background: {STITCH["tertiary_accent"]}; }}
.stitch-bar-green {{ background: {STITCH["outline_variant"]}; }}
.stitch-occ-item {{
  padding: 12px;
  background: {STITCH["background"]};
  border: 1px solid {STITCH["surface_container_high"]};
  border-radius: 4px;
  font-size: 14px;
  font-weight: 500;
  margin-bottom: 4px;
}}
.stitch-status-ok {{
  display: inline-block;
  padding: 4px 10px;
  border-radius: 999px;
  background: #dcfce7;
  color: #166534;
  font-size: 12px;
  font-weight: 600;
  margin-bottom: 8px;
}}
.stitch-status-warn {{
  display: inline-block;
  padding: 4px 10px;
  border-radius: 999px;
  background: #fef9c3;
  color: #854d0e;
  font-size: 12px;
  font-weight: 600;
  margin-bottom: 8px;
}}
.stitch-generate-btn button {{
  background: linear-gradient(90deg, {STITCH["tertiary_container"]}, {STITCH["secondary"]}) !important;
  color: white !important;
  font-weight: 600 !important;
  font-size: 18px !important;
  padding: 14px 20px !important;
  border: none !important;
  border-radius: 8px !important;
  width: 100% !important;
  box-shadow: 0 2px 8px rgba(0, 101, 145, 0.25) !important;
}}
.stitch-generate-btn button:hover {{
  filter: brightness(1.05);
}}
.stitch-preset-row button {{
  border-radius: 999px !important;
  border: 1px solid {STITCH["outline_variant"]} !important;
  background: {STITCH["surface"]} !important;
  color: {STITCH["on_surface_variant"]} !important;
  font-size: 14px !important;
  font-weight: 500 !important;
}}
.stitch-preset-row button:hover {{
  background: {STITCH["surface_container_high"]} !important;
  color: {STITCH["primary"]} !important;
}}
.stitch-right-col {{ min-height: 480px; }}
.rtl {{ direction: rtl; text-align: right; }}
"""


def stitch_nav() -> str:
    return f"""
<header class="stitch-nav">
  <div class="stitch-nav-brand">SKILL-Bridge</div>
  <div class="stitch-nav-links">
    <span>Help</span>
    <span>Documentation</span>
  </div>
</header>
"""


def stitch_form_intro() -> str:
    return """
<div class="stitch-page-title">
  <h1>Build Your Skill Profile</h1>
  <p>Analyze texts to extract, structure, and verify core competencies using our AI engine.</p>
</div>
"""


def stitch_footer(hf_url: str) -> str:
    return f"""
<footer class="stitch-footer">
  <div>
    <span class="stitch-footer-brand">SKILL-Bridge</span>
    <span> · © 2026 SKILL-Bridge</span>
  </div>
  <div class="stitch-footer-links">
    <a href="{html.escape(hf_url)}" target="_blank" rel="noopener">Model on Hugging Face</a>
    <span>ESCO v1.2.1</span>
    <span>Privacy Policy</span>
  </div>
</footer>
"""


def stitch_empty_state() -> str:
    return """
<div class="stitch-empty">
  <div class="stitch-empty-icon">
    <span class="material-symbols-outlined" style="font-size:48px;opacity:0.5;color:#45464d">account_tree</span>
  </div>
  <h3>Awaiting Input</h3>
  <p>Provide source text on the left to generate a structured, AI-verified skill matrix and pathway analysis.</p>
  <div class="stitch-skeleton">
    <div class="stitch-skeleton-bar" style="width:75%;margin:0 auto"></div>
    <div class="stitch-skeleton-chips">
      <div class="stitch-skeleton-chip"></div>
      <div class="stitch-skeleton-chip" style="width:88px"></div>
      <div class="stitch-skeleton-chip" style="width:72px;border-left:2px solid #4fdbc8"></div>
    </div>
    <div class="stitch-skeleton-bar" style="height:4px"></div>
    <div class="stitch-skeleton-bar" style="height:14px"></div>
    <div class="stitch-skeleton-bar" style="height:14px;width:83%"></div>
  </div>
</div>
"""


def stitch_loading_state(elapsed: float, eta: float, stage: str) -> str:
    pct = min(85, int(100 * elapsed / eta)) if eta > 0 else 30
    remaining = max(0, int(eta - elapsed))
    return f"""
<div class="stitch-loading-card">
  <div class="stitch-loader"></div>
  <h3>AI is analyzing your description...</h3>
  <p style="color:#006591;font-size:14px;font-weight:500;margin:0 0 16px">{html.escape(stage)} · {elapsed:.0f}s elapsed · ~{remaining}s remaining</p>
  <div class="stitch-progress-track">
    <div class="stitch-progress-fill" style="width:{pct}%"></div>
  </div>
</div>
"""


def _chips_html(items: list[str], kind: str = "essential") -> str:
    if not items:
        return '<p style="color:#45464d;font-style:italic;margin:0">None listed.</p>'
    css = "stitch-chip stitch-chip-essential" if kind == "essential" else "stitch-chip stitch-chip-optional"
    parts = []
    for item in items:
        verified = ""
        if kind == "essential":
            verified = '<span class="material-symbols-outlined" style="font-size:14px;color:#009485" title="AI mapped">verified</span>'
        parts.append(f'<span class="{css}">{html.escape(item)}{verified}</span>')
    return f'<div class="stitch-chip-grid">{"".join(parts)}</div>'


def _category_bars(categories: dict) -> str:
    digital = len(categories.get("digital") or [])
    transversal = len(categories.get("transversal") or [])
    green = len(categories.get("green") or [])
    total = max(digital + transversal + green, 1)

    def bar(label: str, count: int, css: str, dot: str) -> str:
        pct = int(round(100 * count / total))
        return f"""
<div class="stitch-bar-row">
  <div class="stitch-bar-label">
    <span>{dot} {label}</span><span>{pct}%</span>
  </div>
  <div class="stitch-bar-track"><div class="stitch-bar-fill {css}" style="width:{pct}%"></div></div>
</div>"""

    return (
        bar("Digital", digital, "stitch-bar-digital", "●")
        + bar("Transversal", transversal, "stitch-bar-transversal", "●")
        + bar("Green", green, "stitch-bar-green", "●")
    )


def stitch_results_html(
    result: dict,
    elapsed_s: float,
    schema_ok: bool,
    errors: list[str],
) -> str:
    title = html.escape(result.get("resolved_title") or result.get("canonical_title") or "Skill Profile")
    essential = result.get("essential_skills") or []
    optional = result.get("optional_skills") or []
    related = result.get("related_occupations") or []
    categories = result.get("skill_categories") or {}
    lang = result.get("language")

    if schema_ok and not result.get("needs_review"):
        badge = '<span class="stitch-status-ok">Profile ready</span>'
    elif schema_ok:
        badge = '<span class="stitch-status-warn">Needs manual review</span>'
    else:
        badge = f'<span class="stitch-status-warn">{html.escape(errors[0] if errors else "Validation issue")}</span>'

    related_html = "".join(
        f'<li class="stitch-occ-item">{html.escape(item)}</li>'
        for item in related
    ) or '<p style="color:#45464d;font-style:italic;margin:0">None listed.</p>'
    if related:
        related_html = f'<ul class="stitch-occ-list">{related_html}</ul>'

    minutes = int(elapsed_s // 60)
    seconds = int(elapsed_s % 60)
    timer = f"{minutes}m {seconds}s" if minutes else f"{seconds}s"

    body = f"""
<div class="stitch-profile-header">
  {badge}
  <h2 class="stitch-profile-title">{title}</h2>
  <div class="stitch-profile-sub">
    <span class="material-symbols-outlined" style="font-size:18px;color:#00201c">verified</span>
    AI Generated ESCO Profile
  </div>
  <div class="stitch-stats-row">
    <div><div class="stitch-stat-num">{len(essential)}</div><div class="stitch-stat-lbl">Essential Skills</div></div>
    <div><div class="stitch-stat-num">{len(optional)}</div><div class="stitch-stat-lbl">Optional Skills</div></div>
    <div><div class="stitch-stat-num">{len(related)}</div><div class="stitch-stat-lbl">Related Occ.</div></div>
  </div>
  <div class="stitch-timer-pill">
    <span class="material-symbols-outlined" style="font-size:16px">timer</span>
    Generated in {timer}
  </div>
</div>
<div class="stitch-bento">
  <div>
    <div class="stitch-panel" style="margin-bottom:20px">
      <div class="stitch-panel-head">
        <h2><span class="material-symbols-outlined" style="color:#006591">star</span> Essential Skills</h2>
        <button type="button" class="stitch-copy-btn" data-copy="essential">
          <span class="material-symbols-outlined" style="font-size:16px">content_copy</span> Copy List
        </button>
      </div>
      <div class="stitch-panel-body">{_chips_html(essential, "essential")}</div>
    </div>
    <div class="stitch-panel">
      <div class="stitch-panel-head">
        <h2><span class="material-symbols-outlined">add_circle</span> Optional Skills</h2>
        <button type="button" class="stitch-copy-btn" data-copy="optional">
          <span class="material-symbols-outlined" style="font-size:16px">content_copy</span> Copy List
        </button>
      </div>
      <div class="stitch-panel-body">{_chips_html(optional, "optional")}</div>
    </div>
  </div>
  <div>
    <div class="stitch-panel" style="margin-bottom:20px">
      <div class="stitch-panel-head"><h2>Category Density</h2></div>
      <div class="stitch-panel-body">{_category_bars(categories)}</div>
    </div>
    <div class="stitch-panel">
      <div class="stitch-panel-head">
        <h2><span class="material-symbols-outlined">work_history</span> Related Occupations</h2>
      </div>
      <div class="stitch-panel-body">{related_html}</div>
    </div>
  </div>
</div>
"""
    if lang == "ar":
        return f'<div class="rtl">{body}</div>'
    return body
