# Quase um diapasão — quão puro é um assobio?

A pergunta é se um assobio está perto de uma onda sinusoidal pura. A gravação foi feita com o Osciloscópio de som do phyphox a 26 de novembro de 2026: 480 amostras a 48 kHz, ou seja, 10 ms de som.

- `index.html` — a página final, com o sinal e a sinusoide ajustada, uma lupa interativa, três métodos para medir a frequência, o espetro com os harmónicos, a estabilidade ciclo a ciclo e botões para ouvir.
- `gerar.py` — o script Python (numpy, pandas, scipy) que lê os dados e gera o `index.html`.
- `dados/osciloscopio_assobio_2026-11-26.csv` — a gravação original.

Para gerar de novo a página:

```bash
pip install numpy pandas scipy
python3 gerar.py dados/osciloscopio_assobio_2026-11-26.csv
```

Joaquim Paulino (Quim Manel) · Mestrado em Educação em Informática
