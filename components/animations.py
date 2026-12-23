def scan_html(text="Scanning MRI…"):
    return f'<div class="glass scan" style="height:90px"><span class="k">{text}</span></div>'

def skeleton(h=90): return f'<div class="skel" style="height:{h}px;margin:6px 0"></div>'
