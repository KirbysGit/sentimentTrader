"""Cense emails: one simple, scannable layout for every alert and the weekly summary (Colin, Dec 14 2026).

Every email is built from one small model and sent as HTML with a plain-text twin (multipart/alternative), so it
reads well in Gmail, Apple Mail and Outlook, and still reads in a text-only client:

    {"status": "ok" | "warning" | "failed",      shown as a word with a shape (never color alone)
     "eyebrow": "Nightly run, Dec 13",           small line above the title
     "title": "Two things need a look",          one sentence
     "lead": "...",                              optional, one or two sentences
     "sections": [{"label": "Big moves, 5 days vs SPY",
                   "rows": [{"key": "APLD", "value": "-23.3%", "tone": "neg", "note": "Applied Digital", "mono": True}]}],
     "links": [("Open Cense", url), ("This run", url)],
     "footer": "Watch only, nothing was traded."}

Design (docs/DESIGN_STANDARDS.md, brand tokens from dashboard/brand/carbon.css): light parchment page #F6F1E7 with a white
560 px card, Inter / system sans, 4 px spacing scale, 1 px hairlines, 8 px radius, tabular numbers, mono for tickers.
Green and red only for returns (tone pos / neg); status is calm brass (ok), amber (warning) or red (failed), each with
a word and a shape. No gradients, glows, emoji or hero banners. Clients that honor prefers-color-scheme (Apple Mail,
Outlook on Mac) get the Cense dark palette; Gmail keeps the light one (it ignores the media query, and its app
recolors on its own). Table layout and inline styles only, because Gmail drops most <style> rules.

The Cense mark is the public app icon on the GitHub Pages site (a brand image, nothing private); if images are
blocked the wordmark text still reads. Nothing private beyond what the plain-text email already said is added.
"""
from __future__ import annotations

import html
import os
import smtplib
from email.message import EmailMessage
from typing import Dict, List, Optional, Sequence, Tuple

LIGHT = {"page": "#F6F1E7", "card": "#FFFFFF", "raised": "#EFE9DD", "ink": "#20252C", "ink2": "#565B60",
         "ink3": "#666B70", "border": "#DDD5C6", "accent": "#7D6428", "pos": "#2F7A55", "neg": "#B04646",
         "warn": "#8A5F12", "bad": "#B04646"}
DARK = {"page": "#151719", "card": "#1C1F21", "raised": "#232628", "ink": "#F0EDE6", "ink2": "#B1B3AF",
        "ink3": "#939995", "border": "#34383A", "accent": "#BBA060", "pos": "#79BF9B", "neg": "#D78282",
        "warn": "#E3B56F", "bad": "#D78282"}
FONT = "Inter, -apple-system, 'Segoe UI', Roboto, 'Helvetica Neue', Arial, sans-serif"
MONO = "'IBM Plex Mono', ui-monospace, SFMono-Regular, Menlo, Consolas, monospace"
STATUS = {"ok": ("●", "All fine", "accent"), "warning": ("▲", "Needs a look", "warn"), "failed": ("■", "Failed", "bad")}
MARK_URL = "https://kirbysgit.github.io/sentimentTrader/brand/app-dark-192.png"


def _e(s) -> str:
    return html.escape(str(s if s is not None else ""), quote=True)


def text(model: Dict) -> str:
    """The plain-text twin: same content, same order."""
    st = STATUS.get(model.get("status", "ok"), STATUS["ok"])
    out = [f"{st[1].upper()}: {model.get('title', '')}"]
    if model.get("eyebrow"):
        out.insert(0, model["eyebrow"])
    if model.get("lead"):
        out += ["", model["lead"]]
    for sec in model.get("sections", []):
        out += ["", sec["label"]]
        for r in sec.get("rows", []):
            note = f" ({r['note']})" if r.get("note") else ""
            out.append(f"  {r['key']}: {r.get('value', '')}{note}".rstrip(": "))
    links = [f"{lab}: {url}" for lab, url in model.get("links", []) if url]
    if links:
        out += [""] + links
    if model.get("footer"):
        out += ["", model["footer"]]
    return "\n".join(out) + "\n"


def _row(r: dict) -> str:
    tone = r.get("tone")
    vcol = {"pos": "pos", "neg": "neg", "warn": "warn", "bad": "bad"}.get(tone, "ink")
    key_font = MONO if r.get("mono") else FONT
    note = (f'<div class="t3" style="font-size:12px;line-height:16px;color:{LIGHT["ink2"]};margin-top:2px">{_e(r["note"])}</div>'
            if r.get("note") else "")
    value = r.get("value", "")
    return (f'<tr><td class="hl" style="padding:10px 0;border-top:1px solid {LIGHT["border"]};vertical-align:top">'
            f'<div class="t1" style="font-family:{key_font};font-size:14px;line-height:20px;color:{LIGHT["ink"]};font-weight:600">{_e(r["key"])}</div>{note}</td>'
            f'<td class="hl c-{vcol}" align="right" style="padding:10px 0 10px 16px;border-top:1px solid {LIGHT["border"]};vertical-align:top;'
            f'font-size:14px;line-height:20px;color:{LIGHT[vcol]};font-variant-numeric:tabular-nums;white-space:nowrap;font-weight:600">{_e(value)}</td></tr>')


def render(model: Dict) -> str:
    L = LIGHT
    sym, word, tok = STATUS.get(model.get("status", "ok"), STATUS["ok"])
    pre = _e(model.get("preheader") or model.get("lead") or model.get("title", ""))
    secs = []
    for sec in model.get("sections", []):
        rows = "".join(_row(r) for r in sec.get("rows", []))
        secs.append(f'<tr><td style="padding:20px 24px 0 24px">'
                    f'<div class="t2" style="font-size:11px;line-height:16px;letter-spacing:.06em;text-transform:uppercase;color:{L["ink2"]};font-weight:600;padding-bottom:4px">{_e(sec["label"])}</div>'
                    f'<table role="presentation" width="100%" cellpadding="0" cellspacing="0" border="0">{rows}</table></td></tr>')
    links = [(lab, url) for lab, url in model.get("links", []) if url]
    link_html = ""
    if links:
        first, rest = links[0], links[1:]
        parts = [f'<a class="ca" href="{_e(first[1])}" style="color:{L["accent"]};text-decoration:none;font-weight:600">{_e(first[0])} &rarr;</a>']
        parts += [f'<a class="t2" href="{_e(u)}" style="color:{L["ink2"]};text-decoration:none">{_e(lab)}</a>' for lab, u in rest]
        link_html = (f'<tr><td class="hl" style="padding:20px 24px 24px 24px;font-size:14px;line-height:20px">'
                     + '<span class="t3" style="color:#C3CDDA">&nbsp;&nbsp;&middot;&nbsp;&nbsp;</span>'.join(parts) + "</td></tr>")
    else:
        link_html = '<tr><td style="padding:0 0 24px 0"></td></tr>'
    lead = (f'<div class="t2" style="font-size:14px;line-height:20px;color:{L["ink2"]};padding-top:6px">{_e(model["lead"])}</div>'
            if model.get("lead") else "")
    eyebrow = _e(model.get("eyebrow", ""))
    footer = _e(model.get("footer", ""))
    dark_css = "\n".join([
        "@media (prefers-color-scheme: dark) {",
        f"  .pg {{ background:{DARK['page']} !important; }}",
        f"  .cd {{ background:{DARK['card']} !important; border-color:{DARK['border']} !important; }}",
        f"  .t1 {{ color:{DARK['ink']} !important; }}",
        f"  .t2 {{ color:{DARK['ink2']} !important; }}",
        f"  .t3 {{ color:{DARK['ink3']} !important; }}",
        f"  .hl {{ border-color:{DARK['border']} !important; }}",
        f"  .ca {{ color:{DARK['accent']} !important; }}",
        f"  .c-ink {{ color:{DARK['ink']} !important; }}",
        f"  .c-pos {{ color:{DARK['pos']} !important; }}",
        f"  .c-neg {{ color:{DARK['neg']} !important; }}",
        f"  .c-warn, .s-warn {{ color:{DARK['warn']} !important; }}",
        f"  .c-bad, .s-bad {{ color:{DARK['bad']} !important; }}",
        f"  .s-accent {{ color:{DARK['accent']} !important; }}",
        "}",
    ])
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta name="color-scheme" content="light dark"><meta name="supported-color-schemes" content="light dark">
<title>{_e(model.get('title', 'Cense'))}</title>
<style>
{dark_css}
@media (max-width: 600px) {{ .cd {{ border-radius:0 !important; border-left:0 !important; border-right:0 !important; }} }}
</style></head>
<body class="pg" style="margin:0;padding:0;background:{L['page']};-webkit-font-smoothing:antialiased">
<div style="display:none;max-height:0;overflow:hidden;opacity:0;color:transparent">{pre}</div>
<table role="presentation" class="pg" width="100%" cellpadding="0" cellspacing="0" border="0" style="background:{L['page']}">
<tr><td align="center" style="padding:24px 12px">
<table role="presentation" width="100%" cellpadding="0" cellspacing="0" border="0" style="max-width:560px;font-family:{FONT}">
<tr><td style="padding:0 4px 12px 4px">
  <table role="presentation" width="100%" cellpadding="0" cellspacing="0" border="0"><tr>
    <td style="vertical-align:middle"><img src="{MARK_URL}" width="20" height="20" alt="" style="display:inline-block;vertical-align:middle;border:0;border-radius:4px">
      <span class="t1" style="font-size:15px;line-height:20px;font-weight:700;color:{L['ink']};vertical-align:middle;padding-left:6px;letter-spacing:-0.01em">Cense</span></td>
    <td align="right" class="t2" style="vertical-align:middle;font-size:12px;line-height:16px;color:{L['ink2']}">{eyebrow}</td>
  </tr></table>
</td></tr>
<tr><td class="cd" style="background:{L['card']};border:1px solid {L['border']};border-radius:8px">
  <table role="presentation" width="100%" cellpadding="0" cellspacing="0" border="0">
  <tr><td style="padding:24px 24px 0 24px">
    <div class="s-{tok}" style="font-size:12px;line-height:16px;font-weight:600;color:{L[tok]}">{sym}&nbsp;{_e(word)}</div>
    <div class="t1" style="font-size:20px;line-height:28px;font-weight:700;color:{L['ink']};padding-top:6px;letter-spacing:-0.01em">{_e(model.get('title', ''))}</div>
    {lead}
  </td></tr>
  {''.join(secs)}
  {link_html}
  </table>
</td></tr>
<tr><td class="t3" style="padding:12px 4px 0 4px;font-size:12px;line-height:18px;color:{L['ink3']}">{footer}</td></tr>
</table>
</td></tr></table>
</body></html>"""


def config() -> Optional[dict]:
    c = {k: (os.getenv(k) or "").strip() for k in ("ALERT_SMTP_USER", "ALERT_SMTP_PASS", "ALERT_EMAIL_TO")}
    if not all(c.values()):
        return None
    c["host"] = (os.getenv("ALERT_SMTP_HOST") or "smtp.gmail.com").strip()
    c["port"] = int(os.getenv("ALERT_SMTP_PORT") or 465)
    return c


def message(subject: str, model: Dict, sender: str = "", to: str = "") -> EmailMessage:
    msg = EmailMessage()
    msg["Subject"], msg["From"], msg["To"] = subject, sender, to
    msg.set_content(text(model))
    msg.add_alternative(render(model), subtype="html")
    return msg


def send(subject: str, model: Dict, smtp_cls=None) -> str:
    cfg = config()
    if not cfg:
        return "email off (ALERT_SMTP_USER / ALERT_SMTP_PASS / ALERT_EMAIL_TO not set)"
    msg = message(subject, model, cfg["ALERT_SMTP_USER"], cfg["ALERT_EMAIL_TO"])
    with (smtp_cls or smtplib.SMTP_SSL)(cfg["host"], cfg["port"], timeout=30) as s:
        s.login(cfg["ALERT_SMTP_USER"], cfg["ALERT_SMTP_PASS"])
        s.send_message(msg)
    return f"emailed: {subject}"


def run_url() -> str:
    if os.getenv("GITHUB_REPOSITORY") and os.getenv("GITHUB_RUN_ID"):
        return f"https://github.com/{os.environ['GITHUB_REPOSITORY']}/actions/runs/{os.environ['GITHUB_RUN_ID']}"
    return ""


def body_text(msg: EmailMessage) -> str:
    """Plain-text part of a sent message (tests and logs)."""
    part = msg.get_body(("plain",))
    return part.get_content() if part is not None else msg.get_content()
