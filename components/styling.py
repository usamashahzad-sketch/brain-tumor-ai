import streamlit as st
CSS = """<style>
@import url('https://fonts.googleapis.com/css2?family=Manrope:wght@300;400;600;700&display=swap');
html,body,[class*="css"]{font-family:'Manrope',sans-serif;color:#F4F3F8}
.stApp{background:radial-gradient(900px 500px at 85% -5%,rgba(155,140,255,.16),transparent),radial-gradient(700px 400px at -5% 105%,rgba(84,214,194,.10),transparent),#08090D}
[data-testid=stSidebar]{background:#10131A;border-right:1px solid rgba(255,255,255,.09)}
.glass{background:rgba(255,255,255,.045);border:1px solid rgba(255,255,255,.09);border-radius:16px;padding:18px 20px;backdrop-filter:blur(18px);
box-shadow:inset 0 1px 0 rgba(255,255,255,.06),0 10px 30px rgba(0,0,0,.35);transition:border-color .25s,transform .25s;animation:rise .5s ease both}
.glass:hover{border-color:rgba(155,140,255,.45);transform:translateY(-2px)}
.k{color:#969BAA;font-size:.72rem;letter-spacing:.1em;text-transform:uppercase}.v{font-size:1.9rem;font-weight:300;color:#C3B5FF}
h1,h2,h3{font-weight:300!important;letter-spacing:-.02em}.mint{color:#54D6C2}
.scan{position:relative;overflow:hidden}.scan:after{content:"";position:absolute;left:0;right:0;height:3px;background:linear-gradient(90deg,transparent,#54D6C2,transparent);animation:sc 1.6s linear infinite}
@keyframes sc{from{top:0}to{top:100%}}@keyframes rise{from{opacity:0;transform:translateY(8px)}to{opacity:1;transform:none}}
@media (prefers-reduced-motion:reduce){*{animation:none!important;transition:none!important}}
.stButton>button{background:linear-gradient(135deg,#9B8CFF,#7a6bea);color:#fff;border:0;border-radius:10px}
</style>"""
EXTRA = """<style>@property --n{syntax:'<integer>';initial-value:0;inherits:false}
.cnt{animation:cnt 1.1s ease-out both;counter-reset:n var(--n)}.cnt:after{content:counter(n)}@keyframes cnt{from{--n:0}}
[data-testid=stSidebarNav]{display:none}.topbar{display:flex;justify-content:space-between;align-items:center;padding:10px 18px;margin-bottom:14px}
.page{animation:rise .45s ease both}</style>"""
CSS = CSS + EXTRA
def style(fig): fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", colorway=["#9B8CFF", "#54D6C2", "#C3B5FF", "#D6A86C"]); return fig
RESP = """<style>
html,body{overflow-x:hidden}.block-container{padding:1.6rem clamp(.8rem,3vw,3rem)!important;max-width:1500px}
img,canvas,svg,.stPlotlyChart,[data-testid=stDataFrame]{max-width:100%}[data-testid=stDataFrame],[data-testid=stTable]{overflow-x:auto}
h1{font-size:clamp(1.5rem,3.2vw,2.3rem)!important}
.skel{border-radius:14px;background:linear-gradient(100deg,rgba(255,255,255,.04) 30%,rgba(255,255,255,.12) 50%,rgba(255,255,255,.04) 70%);background-size:200% 100%;animation:shim 1.3s linear infinite}
@keyframes shim{from{background-position:200% 0}to{background-position:-200% 0}}@keyframes fade{from{opacity:0}to{opacity:1}}
[data-testid=stVerticalBlock]>div{animation:rise .5s cubic-bezier(.2,.7,.2,1) both}[data-testid=stVerticalBlock]>div:nth-child(2){animation-delay:.04s}[data-testid=stVerticalBlock]>div:nth-child(3){animation-delay:.08s}[data-testid=stVerticalBlock]>div:nth-child(4){animation-delay:.12s}[data-testid=stVerticalBlock]>div:nth-child(n+5){animation-delay:.16s}
.stPlotlyChart{animation:fade .9s ease both}.stProgress>div>div>div{background:linear-gradient(90deg,#9B8CFF,#54D6C2)!important;transition:width .4s ease}
.stButton>button,.stDownloadButton>button{transition:transform .2s,box-shadow .2s}.stButton>button:hover,.stDownloadButton>button:hover{transform:translateY(-1px);box-shadow:0 6px 18px rgba(155,140,255,.35)}
@media(max-width:1100px){[data-testid=stColumn],[data-testid=column]{min-width:calc(50% - 1rem)!important}}
@media(max-width:768px){[data-testid=stHorizontalBlock]{flex-wrap:wrap!important;gap:.7rem!important}[data-testid=stColumn],[data-testid=column]{min-width:100%!important;flex:1 1 100%!important}.v{font-size:1.45rem}.topbar{flex-direction:column;align-items:flex-start;gap:4px}.glass{padding:14px}}
@media(prefers-reduced-motion:reduce){*{animation:none!important;transition:none!important}}
</style>"""
CSS = CSS + RESP

CSS = CSS + "<style>.block-container{padding-top:4.5rem!important}[data-testid=stHeader]{background:transparent!important}</style>"
