"""Lucide icons (inline SVG paths) injected into the sidebar radio via CSS so navigation keeps Streamlit state (no page reloads)."""
I = {
 "Overview": '<rect width="7" height="9" x="3" y="3" rx="1"/><rect width="7" height="5" x="14" y="3" rx="1"/><rect width="7" height="9" x="14" y="12" rx="1"/><rect width="7" height="5" x="3" y="16" rx="1"/>',
 "Dataset Explorer": '<ellipse cx="12" cy="5" rx="9" ry="3"/><path d="M3 5V19A9 3 0 0 0 21 19V5"/><path d="M3 12A9 3 0 0 0 21 12"/>',
 "Model Training": '<rect width="16" height="16" x="4" y="4" rx="2"/><rect width="6" height="6" x="9" y="9" rx="1"/><path d="M15 2v2M15 20v2M2 15h2M2 9h2M20 15h2M20 9h2M9 2v2M9 20v2"/>',
 "Hyperparameter Optimization": '<path d="M10 2v7.527a2 2 0 0 1-.211.896L4.72 20.55a1 1 0 0 0 .9 1.45h12.76a1 1 0 0 0 .9-1.45l-5.069-10.127A2 2 0 0 1 14 9.527V2"/><path d="M8.5 2h7"/><path d="M7 16h10"/>',
 "MRI Prediction": '<path d="M3 7V5a2 2 0 0 1 2-2h2"/><path d="M17 3h2a2 2 0 0 1 2 2v2"/><path d="M21 17v2a2 2 0 0 1-2 2h-2"/><path d="M7 21H5a2 2 0 0 1-2-2v-2"/><path d="M7 12h10"/>',
 "Model Evaluation": '<path d="M3 3v18h18"/><path d="M18 17V9"/><path d="M13 17V5"/><path d="M8 17v-3"/>',
 "Explainable AI": '<path d="M2.062 12.348a1 1 0 0 1 0-.696 10.75 10.75 0 0 1 19.876 0 1 1 0 0 1 0 .696 10.75 10.75 0 0 1-19.876 0"/><circle cx="12" cy="12" r="3"/>',
 "Model Management": '<path d="m12.83 2.18a2 2 0 0 0-1.66 0L2.6 6.08a1 1 0 0 0 0 1.83l8.58 3.91a2 2 0 0 0 1.66 0l8.58-3.9a1 1 0 0 0 0-1.83Z"/><path d="m22 17.65-9.17 4.16a2 2 0 0 1-1.66 0L2 17.65"/><path d="m22 12.65-9.17 4.16a2 2 0 0 1-1.66 0L2 12.65"/>',
 "Checkpoints": '<path d="M15.2 3a2 2 0 0 1 1.4.6l3.8 3.8a2 2 0 0 1 .6 1.4V19a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2z"/><path d="M17 21v-7a1 1 0 0 0-1-1H8a1 1 0 0 0-1 1v7"/><path d="M7 3v4a1 1 0 0 0 1 1h7"/>',
 "Prediction History": '<path d="M3 12a9 9 0 1 0 9-9 9.75 9.75 0 0 0-6.74 2.74L3 8"/><path d="M3 3v5h5"/><path d="M12 7v5l4 2"/>',
 "Settings": '<line x1="21" x2="14" y1="4" y2="4"/><line x1="10" x2="3" y1="4" y2="4"/><line x1="21" x2="12" y1="12" y2="12"/><line x1="8" x2="3" y1="12" y2="12"/><line x1="21" x2="16" y1="20" y2="20"/><line x1="12" x2="3" y1="20" y2="20"/><line x1="14" x2="14" y1="2" y2="6"/><line x1="8" x2="8" y1="10" y2="14"/><line x1="16" x2="16" y1="18" y2="22"/>'}
def _uri(inner, color):
    svg = f"<svg xmlns='http://www.w3.org/2000/svg' width='18' height='18' viewBox='0 0 24 24' fill='none' stroke='{color}' stroke-width='1.75' stroke-linecap='round' stroke-linejoin='round'>{inner.replace(chr(34), chr(39))}</svg>"
    return 'url("data:image/svg+xml;utf8,' + svg.replace("#", "%23") + '")'
def nav_css(names):
    R = '[data-testid=stSidebar] [role=radiogroup]'
    css = f"""{R}{{gap:3px}}{R} label{{padding:9px 12px;border-radius:10px;border:1px solid transparent;transition:background .2s,transform .2s,border-color .2s;cursor:pointer;width:100%}}
{R} label>div:not(:has(p)){{display:none}}{R} label:hover{{background:rgba(255,255,255,.05);transform:translateX(3px)}}
{R} label:has(input:checked){{background:rgba(155,140,255,.14);border-color:rgba(155,140,255,.4);box-shadow:inset 2px 0 0 #9B8CFF}}
{R} label p{{display:flex;align-items:center;gap:11px;font-size:.9rem;color:#969BAA;margin:0;transition:color .2s}}{R} label:has(input:checked) p,{R} label:hover p{{color:#F4F3F8}}
{R} label p::before{{content:"";width:18px;height:18px;flex:none;background-size:contain;background-repeat:no-repeat}}"""
    for i, n in enumerate(names, 1):
        css += f'{R}>:nth-child({i}) p::before{{background-image:{_uri(I[n], "#969BAA")}}}{R}>:nth-child({i}):has(input:checked) p::before{{background-image:{_uri(I[n], "#54D6C2")}}}'
    return f"<style>{css}</style>"
