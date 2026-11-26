"""Gera index.html a partir da gravação do Osciloscópio de Som (phyphox) de 26-11-2026.
Uso: python3 gerar.py "dados/Audio data.csv"
Autor: Joaquim Paulino (Quim Manel) — Mestrado em Educação em Informática
"""
import sys, json, math
import numpy as np
import pandas as pd
from scipy.optimize import curve_fit

FICH = sys.argv[1] if len(sys.argv) > 1 else "dados/osciloscopio_assobio_2026-11-26.csv"
d = pd.read_csv(FICH)
d.columns = ["t_ms", "a"]
t = d.t_ms.values / 1000.0
y = d.a.values - d.a.mean()
n = len(y)
fs = 1.0 / np.median(np.diff(t))
janela_ms = (t[-1] - t[0]) * 1000 + 1000 / fs

# ---------- 1) FFT (janela de Hann + zero-padding) ----------
N = 1 << 16
F = np.abs(np.fft.rfft(y * np.hanning(n), N))
fr = np.fft.rfftfreq(N, 1 / fs)
k = np.argmax(F)
f_fft = fr[k]
FdB = 20 * np.log10(F / F[k] + 1e-12)

harm = []
for h in range(2, 6):
    m = (fr > h * f_fft * 0.92) & (fr < h * f_fft * 1.08)
    harm.append(dict(h=h, f=float(h * f_fft), db=float(FdB[m].max())))

# ---------- 2) passagens por zero (subida) ----------
zc = np.where((y[:-1] < 0) & (y[1:] >= 0))[0]
tz = t[zc] - y[zc] * (t[zc + 1] - t[zc]) / (y[zc + 1] - y[zc])
per = np.diff(tz)
f_zc = 1 / per.mean()
var_per = per.std() / per.mean() * 100

# ---------- 3) ajuste de uma sinusoide ----------
sen = lambda tt, A, f, ph, c: A * np.sin(2 * np.pi * f * tt + ph) + c
p, _ = curve_fit(sen, t, y, p0=[y.std() * 1.41, f_fft, 0, 0])
if p[0] < 0:
    p[0] = -p[0]; p[2] += math.pi
ajuste = sen(t, *p)
resid = y - ajuste
R2 = 1 - resid.var() / y.var()
f_fit = p[1]

# nota musical mais próxima
NOTAS = ["Dó", "Dó♯", "Ré", "Ré♯", "Mi", "Fá", "Fá♯", "Sol", "Sol♯", "Lá", "Lá♯", "Si"]
midi = 69 + 12 * math.log2(f_fit / 440)
mr = round(midi)
nota = f"{NOTAS[mr % 12]}{mr // 12 - 1}"
f_nota = 440 * 2 ** ((mr - 69) / 12)
cents = 1200 * math.log2(f_fit / f_nota)
ciclos = janela_ms / 1000 * f_fit
lambda_cm = 343 / f_fit * 100

def f(v, c=1):
    return f"{v:,.{c}f}".replace(",", " ").replace(".", ",")

# ---------- paleta (sem azul) ----------
TINTA, CINZA, ACENTO = "#1a1a1a", "#8a8a8a", "#c0392b"
AMEIXA, BORDO, LARANJA, OURO = "#3d1c32", "#7a2048", "#e67e22", "#f1c40f"

# ---------- SVG A: sinal completo + sinusoide ajustada ----------
W, H, L, R, T, B = 900, 300, 50, 15, 15, 35
ymax = max(abs(y).max(), abs(ajuste).max()) * 1.1
def X(ms): return L + ms / janela_ms * (W - L - R)
def Y(v): return T + (ymax - v) / (2 * ymax) * (H - T - B)
g = [f'<line x1="{L}" x2="{W-R}" y1="{Y(0):.1f}" y2="{Y(0):.1f}" stroke="#ccc"/>']
for ms in range(0, 11, 1):
    g.append(f'<line x1="{X(ms):.1f}" x2="{X(ms):.1f}" y1="{T}" y2="{H-B}" stroke="#eee"/>'
             f'<text x="{X(ms):.1f}" y="{H-B+18}" font-size="11" text-anchor="middle">{ms} ms</text>')
g.append(f'<polyline fill="none" stroke="{LARANJA}" stroke-width="2.4" points="'
         + " ".join(f"{X(a*1000):.1f},{Y(b):.1f}" for a, b in zip(t, y)) + '"/>')
g.append(f'<polyline fill="none" stroke="{TINTA}" stroke-width="1" stroke-dasharray="4 3" points="'
         + " ".join(f"{X(a*1000):.1f},{Y(b):.1f}" for a, b in zip(t, ajuste)) + '"/>')
for z in tz:
    g.append(f'<circle cx="{X(z*1000):.1f}" cy="{Y(0):.1f}" r="2.6" fill="{BORDO}"/>')
g.append(f'<text x="{L-8}" y="{Y(0)+4:.1f}" font-size="11" text-anchor="end">0</text>')
svg_sinal = f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="Sinal do microfone e sinusoide ajustada">{"".join(g)}</svg>'

# ---------- SVG B: espetro em dB ----------
W2, H2, L2, B2 = 900, 330, 55, 40
fmax, dbmin = 16000, -70
def X2(hz): return L2 + hz / fmax * (W2 - L2 - 15)
def Y2(db): return 15 + (0 - max(db, dbmin)) / (0 - dbmin) * (H2 - 15 - B2)
m = fr <= fmax
idx = np.where(m)[0][::8]
e = []
for db in range(0, dbmin - 1, -10):
    e.append(f'<line x1="{L2}" x2="{W2-15}" y1="{Y2(db):.1f}" y2="{Y2(db):.1f}" stroke="#eee"/>'
             f'<text x="{L2-8}" y="{Y2(db)+4:.1f}" font-size="11" text-anchor="end">{db}</text>')
for hz in range(0, fmax + 1, 2000):
    e.append(f'<text x="{X2(hz):.1f}" y="{H2-B2+18}" font-size="11" text-anchor="middle">{hz//1000} kHz</text>')
e.append(f'<rect x="{L2}" y="{Y2(-40):.1f}" width="{W2-15-L2}" height="{Y2(dbmin)-Y2(-40):.1f}" fill="#f4efe8"/>'
         f'<text x="{W2-20}" y="{Y2(-40)+14:.1f}" font-size="11" text-anchor="end" fill="{CINZA}">zona abaixo de −40 dB (≈ 1 % da amplitude do pico)</text>')
pts = " ".join(f"{X2(fr[i]):.1f},{Y2(FdB[i]):.1f}" for i in idx)
e.append(f'<polygon points="{X2(0):.1f},{Y2(dbmin):.1f} {pts} {X2(fr[idx[-1]]):.1f},{Y2(dbmin):.1f}" fill="{LARANJA}33" stroke="{BORDO}" stroke-width="1.4"/>')
e.append(f'<circle cx="{X2(f_fft):.1f}" cy="{Y2(0):.1f}" r="5" fill="{ACENTO}"/>'
         f'<text x="{X2(f_fft)+10:.1f}" y="{Y2(0)+14:.1f}" font-size="12" font-weight="700">{f(f_fft,0)} Hz — o assobio</text>')
for hh in harm:
    if hh["f"] < fmax:
        e.append(f'<line x1="{X2(hh["f"]):.1f}" x2="{X2(hh["f"]):.1f}" y1="{Y2(0):.1f}" y2="{Y2(dbmin):.1f}" stroke="{AMEIXA}" stroke-dasharray="3 4"/>'
                 f'<text x="{X2(hh["f"])+4:.1f}" y="{Y2(-8):.1f}" font-size="11" fill="{AMEIXA}">{hh["h"]}×</text>')
e.append(f'<text x="{L2}" y="11" font-size="11" fill="{CINZA}">dB (relativo ao pico)</text>')
svg_esp = f'<svg viewBox="0 0 {W2} {H2}" role="img" aria-label="Espetro do assobio em decibéis">{"".join(e)}</svg>'

# ---------- SVG C: períodos ciclo a ciclo ----------
W3, H3, L3, B3 = 900, 220, 55, 35
pus = per * 1e6
pmed = pus.mean()
lo, hi = pmed * 0.95, pmed * 1.05
def X3(i): return L3 + (i + 0.5) / len(pus) * (W3 - L3 - 15)
def Y3(v): return 15 + (hi - v) / (hi - lo) * (H3 - 15 - B3)
c = [f'<line x1="{L3}" x2="{W3-15}" y1="{Y3(pmed):.1f}" y2="{Y3(pmed):.1f}" stroke="{TINTA}" stroke-dasharray="5 4"/>'
     f'<text x="{W3-18}" y="{Y3(pmed)-6:.1f}" font-size="11" text-anchor="end">média {f(pmed,1)} µs</text>']
for v in [lo, pmed, hi]:
    c.append(f'<text x="{L3-8}" y="{Y3(v)+4:.1f}" font-size="11" text-anchor="end">{f(v,0)}</text>')
bw = (W3 - L3 - 15) / len(pus)
for i, v in enumerate(pus):
    col = BORDO if v > pmed else LARANJA
    c.append(f'<rect x="{X3(i)-bw*0.35:.1f}" y="{min(Y3(v),Y3(pmed)):.1f}" width="{bw*0.7:.1f}" height="{abs(Y3(v)-Y3(pmed)):.1f}" fill="{col}"/>'
             f'<circle cx="{X3(i):.1f}" cy="{Y3(v):.1f}" r="3" fill="{TINTA}"/>')
    if i % 2 == 0:
        c.append(f'<text x="{X3(i):.1f}" y="{H3-B3+18}" font-size="10" text-anchor="middle">{i+1}</text>')
c.append(f'<text x="{L3}" y="11" font-size="11" fill="{CINZA}">duração de cada ciclo (µs)</text>')
svg_per = f'<svg viewBox="0 0 {W3} {H3}" role="img" aria-label="Duração de cada ciclo">{"".join(c)}</svg>'

dados_js = json.dumps({"t": [round(v * 1000, 5) for v in t], "y": [round(float(v), 5) for v in y],
                       "fit": [round(float(v), 5) for v in ajuste], "f": f_fit, "fs": fs})

html = f"""<!DOCTYPE html>
<html lang="pt-PT">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Quase um diapasão · Quão puro é um assobio?</title>
<style>
:root {{ --tinta:{TINTA}; --cinza:#6b625c; --papel:#faf7f2; --linha:#e3ddd5; --acento:{ACENTO}; }}
* {{ box-sizing:border-box }}
body {{ margin:0; background:var(--papel); color:var(--tinta); font-family: Georgia, "Times New Roman", serif; line-height:1.55 }}
header, main, footer {{ max-width:980px; margin:0 auto; padding:0 20px }}
header {{ padding-top:36px; border-bottom:3px solid var(--tinta) }}
.kicker {{ font:700 12px/1 system-ui, sans-serif; letter-spacing:.14em; text-transform:uppercase; color:var(--acento) }}
h1 {{ font-size:clamp(30px,5vw,48px); margin:.3em 0 .1em; line-height:1.1 }}
.sub {{ font-size:19px; color:var(--cinza); margin:0 0 22px }}
h2 {{ font-size:24px; margin:44px 0 6px; border-left:6px solid var(--acento); padding-left:12px }}
p.nota {{ color:var(--cinza); font-size:15px; margin-top:4px }}
.numeros {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(150px,1fr)); gap:12px; margin:26px 0 }}
.numeros div {{ background:#fff; border:1px solid var(--linha); border-top:4px solid var(--tinta); padding:12px 14px }}
.numeros b {{ display:block; font:700 26px/1.1 system-ui, sans-serif }}
.numeros span {{ font:13px system-ui, sans-serif; color:var(--cinza) }}
.cartao {{ background:#fff; border:1px solid var(--linha); padding:16px; margin-top:12px }}
svg {{ width:100%; height:auto; font-family:system-ui, sans-serif; display:block }}
.legenda {{ display:flex; flex-wrap:wrap; gap:18px; font:13px system-ui, sans-serif; margin-top:8px }}
.legenda i {{ display:inline-block; width:24px; height:4px; margin-right:6px; vertical-align:middle }}
table {{ width:100%; border-collapse:collapse; font:15px system-ui, sans-serif }}
th, td {{ padding:8px 10px; text-align:left; border-bottom:1px solid var(--linha) }}
th {{ background:var(--tinta); color:#fff }}
tbody tr:nth-child(even) {{ background:#f4f0ea }}
.destaque {{ background:#fff; border-left:6px solid var(--acento); padding:14px 18px; font-size:18px; margin:18px 0 }}
.controlo {{ font:14px system-ui, sans-serif; display:flex; gap:14px; align-items:center; flex-wrap:wrap; margin-bottom:8px }}
input[type=range] {{ flex:1; min-width:200px; accent-color:var(--acento) }}
button {{ font:600 14px system-ui, sans-serif; background:var(--tinta); color:#fff; border:0; padding:10px 16px; cursor:pointer }}
button:hover {{ background:var(--acento) }}
footer {{ margin-top:50px; padding:24px 20px 40px; border-top:1px solid var(--linha); font:13px system-ui, sans-serif; color:var(--cinza) }}
a {{ color:var(--acento) }}
</style>
</head>
<body>
<header>
  <div class="kicker">Caderno de campo · Osciloscópio de som · 26 nov 2026</div>
  <h1>Quase um diapasão</h1>
  <p class="sub">Quão perto de uma onda sinusoidal pura está o meu assobio?</p>
</header>
<main>
<section class="numeros">
  <div><b>{f(f_fit,0)} Hz</b><span>frequência do assobio</span></div>
  <div><b>{nota}</b><span>nota mais próxima ({f(f_nota,0)} Hz, {f(cents,0)} cents)</span></div>
  <div><b>{f(R2*100,1)} %</b><span>do sinal explicado por uma única sinusoide</span></div>
  <div><b>{f(ciclos,1)}</b><span>ciclos completos em {f(janela_ms,0)} ms</span></div>
  <div><b>{n}</b><span>amostras a {f(fs/1000,0)} kHz</span></div>
</section>

<div class="destaque">O meu assobio é <b>quase uma sinusoide pura</b>: uma só onda de <b>{f(f_fit,0)} Hz</b> explica {f(R2*100,1)} % do que o microfone mediu,
e os harmónicos (2×, 3×, …) ficam todos mais de 40 dB abaixo do pico.</div>

<h2>1. O que o microfone registou</h2>
<p class="nota">Linha laranja: as {n} leituras do microfone. Tracejado preto: a sinusoide que melhor se ajusta.
Pontos bordô: cada vez que o sinal passa por zero a subir — o início de um novo ciclo.</p>
<div class="cartao">{svg_sinal}
<div class="legenda"><span><i style="background:{LARANJA}"></i>medição</span><span><i style="background:{TINTA}"></i>sinusoide ajustada</span><span><i style="background:{BORDO};height:8px;width:8px;border-radius:50%"></i>passagem por zero</span></div></div>

<h2>2. Lupa: um milissegundo de cada vez</h2>
<p class="nota">Arrasta o cursor para percorrer a gravação. Cada ponto é uma amostra (uma a cada {f(1e6/fs,1)} µs).</p>
<div class="cartao">
  <div class="controlo"><label for="lupa">início:</label><input id="lupa" type="range" min="0" max="{janela_ms-1:.2f}" step="0.05" value="0"><span id="lupa-txt">0,00 ms</span></div>
  <svg id="zoom" viewBox="0 0 900 260"></svg>
</div>

<h2>3. Três maneiras de medir a frequência</h2>
<div class="cartao">
<table>
<thead><tr><th>Método</th><th>Como funciona</th><th>Resultado</th></tr></thead>
<tbody>
<tr><td>Espetro (FFT)</td><td>Decompõe o sinal em frequências e procura a mais forte</td><td>{f(f_fft,0)} Hz</td></tr>
<tr><td>Passagens por zero</td><td>Mede o tempo entre {len(tz)} inícios de ciclo e faz a média</td><td>{f(f_zc,0)} Hz</td></tr>
<tr><td>Ajuste de sinusoide</td><td>Procura a amplitude, frequência e fase que melhor encaixam nos dados</td><td>{f(f_fit,0)} Hz</td></tr>
</tbody></table>
<p class="nota">Os três métodos concordam a menos de {f(max(f_fft,f_zc,f_fit)-min(f_fft,f_zc,f_fit),0)} Hz ({f((max(f_fft,f_zc,f_fit)-min(f_fft,f_zc,f_fit))/f_fit*100,1)} %).</p>
</div>

<h2>4. O espetro: onde estão os harmónicos?</h2>
<p class="nota">Num instrumento musical, os harmónicos (2×, 3×, 4× a frequência) dão o timbre. Aqui praticamente não existem:
{", ".join(f"{hh['h']}× = {f(hh['db'],0)} dB" for hh in harm)}.</p>
<div class="cartao">{svg_esp}</div>

<h2>5. O assobio é estável?</h2>
<p class="nota">Duração de cada um dos {len(pus)} ciclos medidos entre passagens por zero. A variação típica é de apenas {f(var_per,1)} %
— parte dela vem de o microfone só medir de {f(1e6/fs,1)} em {f(1e6/fs,1)} µs.</p>
<div class="cartao">{svg_per}</div>

<h2>6. Ouvir</h2>
<p class="nota">Compara a sinusoide perfeita de {f(f_fit,0)} Hz com os {f(janela_ms,0)} ms gravados, repetidos em ciclo durante 1 segundo. Atenção: é um som agudo — baixa o volume.</p>
<div class="cartao controlo">
  <button id="b-sin">▶ Sinusoide pura</button>
  <button id="b-gra">▶ Gravação em ciclo</button>
</div>

<h2>7. Limitações</h2>
<div class="cartao"><ul>
<li>Só {f(janela_ms,0)} ms de som: a FFT, sozinha, só distingue frequências a cada {f(fs/n,0)} Hz; o zero-padding e o ajuste da sinusoide afinam o valor, mas a nota pode variar ao longo de um assobio mais longo.</li>
<li>A amplitude está em unidades arbitrárias (o microfone não está calibrado), por isso só comparo valores relativos (dB em relação ao pico).</li>
<li>Os {f(100-R2*100,1)} % que a sinusoide não explica incluem ruído de fundo e o próprio microfone e conversor do telemóvel, não só o assobio.</li>
<li>Ao repetir a gravação em ciclo há um pequeno salto em cada repetição, que se ouve como um ligeiro zumbido.</li>
</ul></div>
</main>
<footer>
Joaquim Paulino (Quim Manel) · Mestrado em Educação em Informática · Dados recolhidos com phyphox (Osciloscópio de som) ·
Página gerada com Python (numpy, pandas, scipy) a partir de <code>gerar.py</code>.<br><a href="Caderno_Executado_do_Assobio.html">Caderno executado (HTML)</a> · <a href="Caderno_do_Assobio.ipynb" download>Notebook Python (.ipynb)</a> · <a href="https://github.com/QuimManel/Assobio">Código e dados no GitHub</a>
</footer>

<script>
const D = {dados_js};
const W = 900, H = 260, L = 50, R = 15, T = 15, B = 35, JAN = 1.0;
const ymax = Math.max(...D.y.map(Math.abs)) * 1.15;
const zoom = document.getElementById('zoom'), lupa = document.getElementById('lupa'), txt = document.getElementById('lupa-txt');
const fmt = (v, c) => v.toFixed(c).replace('.', ',');
function desenha(t0) {{
  const X = ms => L + (ms - t0) / JAN * (W - L - R), Y = v => T + (ymax - v) / (2 * ymax) * (H - T - B);
  let s = `<line x1="${{L}}" x2="${{W-R}}" y1="${{Y(0)}}" y2="${{Y(0)}}" stroke="#ccc"/>`;
  for (let k = 0; k <= 10; k++) {{ const ms = t0 + k * JAN / 10;
    s += `<line x1="${{X(ms)}}" x2="${{X(ms)}}" y1="${{T}}" y2="${{H-B}}" stroke="#eee"/><text x="${{X(ms)}}" y="${{H-B+18}}" font-size="11" text-anchor="middle">${{fmt(ms,1)}}</text>`; }}
  const idx = D.t.map((v, i) => i).filter(i => D.t[i] >= t0 - 0.03 && D.t[i] <= t0 + JAN + 0.03);
  s += `<polyline fill="none" stroke="{TINTA}" stroke-dasharray="4 3" points="${{idx.map(i => X(D.t[i]) + ',' + Y(D.fit[i])).join(' ')}}"/>`;
  s += `<polyline fill="none" stroke="{LARANJA}" stroke-width="2.4" points="${{idx.map(i => X(D.t[i]) + ',' + Y(D.y[i])).join(' ')}}"/>`;
  s += idx.map(i => `<circle cx="${{X(D.t[i])}}" cy="${{Y(D.y[i])}}" r="3.4" fill="{BORDO}"><title>amostra ${{i+1}} · ${{fmt(D.t[i],3)}} ms</title></circle>`).join('');
  s += `<text x="${{W-R}}" y="${{H-4}}" font-size="11" text-anchor="end">tempo (ms)</text>`;
  zoom.innerHTML = s; txt.textContent = fmt(t0, 2) + ' – ' + fmt(t0 + JAN, 2) + ' ms';
}}
lupa.addEventListener('input', () => desenha(+lupa.value)); desenha(0);

let ctx = null;
function toca(buf) {{
  try {{ ctx = ctx || new (window.AudioContext || window.webkitAudioContext)();
    const src = ctx.createBufferSource(), g = ctx.createGain(); g.gain.value = 0.25;
    src.buffer = buf; src.connect(g).connect(ctx.destination); src.start(); }} catch (e) {{ console.log(e); }}
}}
function buffer(fn) {{
  ctx = ctx || new (window.AudioContext || window.webkitAudioContext)();
  const sr = ctx.sampleRate, b = ctx.createBuffer(1, sr, sr), c = b.getChannelData(0);
  for (let i = 0; i < sr; i++) {{ const env = Math.min(1, i / 400, (sr - i) / 400); c[i] = fn(i, sr) * env; }}
  return b;
}}
const mx = Math.max(...D.y.map(Math.abs));
document.getElementById('b-sin').onclick = () => toca(buffer((i, sr) => 0.8 * Math.sin(2 * Math.PI * D.f * i / sr)));
document.getElementById('b-gra').onclick = () => toca(buffer((i, sr) => {{
  const tms = (i / sr * 1000) % (D.y.length / D.fs * 1000), k = Math.min(D.y.length - 1, Math.floor(tms / 1000 * D.fs));
  return 0.8 * D.y[k] / mx; }}));
</script>
</body>
</html>"""
open("index.html", "w", encoding="utf-8").write(html)
print(f"fs={fs:.0f} fft={f_fft:.1f} zc={f_zc:.1f} fit={f_fit:.1f} R2={R2:.4f} nota={nota} cents={cents:.1f} var={var_per:.2f}%", harm)
