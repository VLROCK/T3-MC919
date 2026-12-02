"""Recria figuras e tabelas do relatório a partir dos resultados locais.

Uso: python relatorio/gerar_figuras.py
Não lê nem avalia imagens da partição de teste.
"""
from pathlib import Path
import csv
import hashlib
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BASE = Path(__file__).resolve().parent
ROOT = BASE.parent
FIG = BASE / "imagens"
TAB = BASE / "tabelas"
DATA = BASE / "dados"
for directory in (FIG, TAB, DATA):
    directory.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 10,
    "axes.labelsize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "axes.spines.top": False, "axes.spines.right": False,
    "pdf.fonttype": 42, "ps.fonttype": 42,
})
ORDER = ["authentic", "orb", "sift", "dct", "cnn", "vit"]
NAMES = ["Authentic", "ORB", "SIFT", "DCT", "CNN", "ViT"]
COLORS = ["#87929d", "#7396b4", "#376e84", "#bf685e", "#cc963e", "#32816d"]
SOURCES = []


def read_json(relative):
    p = ROOT / relative
    SOURCES.append(p)
    return json.loads(p.read_text(encoding="utf-8"))


def read_csv(relative):
    p = ROOT / relative
    SOURCES.append(p)
    with p.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def number(value, digits=2):
    return f"{value:.{digits}f}".replace(".", ",")


def save(fig, name):
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(FIG / f"{name}.png", bbox_inches="tight", dpi=240)
    plt.close(fig)


split = read_json("splits/split_metadata.json")
eda = read_json("outputs/eda/summary.json")
images = read_csv("outputs/eda/image_statistics.csv")
instances = read_csv("outputs/eda/instance_statistics.csv")
metrics = {
    name: read_json(f"outputs/{name}/{'calibrated' if name in ('cnn', 'vit') else 'val'}/metrics.json")
    for name in ORDER
}
histories = {name: read_json(f"outputs/{name}/history.json") for name in ("cnn", "vit")}
summaries = {name: read_json(f"outputs/{name}/training_summary.json") for name in ("cnn", "vit")}
searches = {name: read_csv(f"outputs/{name}/calibrated/search.csv") for name in ("cnn", "vit")}
for name, result in metrics.items():
    scores = read_csv(f"outputs/{name}/{'calibrated' if name in ('cnn', 'vit') else 'val'}/per_image_scores.csv")
    assert len(scores) == result["n_images"] == 766
    assert np.isclose(np.mean([float(row["score"]) for row in scores]), result["S"])

# Figura de análise exploratória: somente imagens e anotações do treino.
fig, axs = plt.subplots(2, 2, figsize=(7.0, 3.5), layout="constrained")
ax = axs[0, 0]
width = np.array([float(r["width"]) for r in images])
height = np.array([float(r["height"]) for r in images])
ax.scatter(width, height, s=3, alpha=.22, color="#376e84", rasterized=True)
ax.set(xscale="log", yscale="log", xlabel="Largura (pixels; log)", ylabel="Altura (pixels; log)", title="(a) Dimensões heterogêneas")
ax = axs[0, 1]
ratios = np.array([float(r["aspect_ratio"]) for r in images])
ax.hist(ratios, bins=np.geomspace(.12, 20, 30), color="#376e84", edgecolor="white", lw=.4)
ax.set(xscale="log", xlabel="Largura / altura (log)", ylabel="Imagens", title="(b) Proporção das imagens")
ax = axs[1, 0]
areas = np.array([float(r["area_fraction"]) * 100 for r in instances])
ax.hist(areas, bins=np.geomspace(areas.min(), areas.max(), 30), color="#32816d", edgecolor="white", lw=.4)
ax.axvline(np.median(areas), color="#7a4a21", ls="--", lw=1)
ax.set(xscale="log", xlabel="Área relativa da instância (%; log)", ylabel="Instâncias", title="(c) Mediana da área: 1,14%")
ax = axs[1, 1]
forged = [r for r in images if int(r["label"]) == 1]
ns = range(1, 6)
values = [sum(int(r["n_instances"]) == n for r in forged) for n in ns]
ax.bar(list(ns), values, color="#cc963e")
for n, v in zip(ns, values):
    ax.text(n, v + 25, str(v), ha="center", fontsize=8)
ax.set(xlabel="Instâncias por imagem forjada", ylabel="Imagens", title="(d) Predomínio de uma instância", ylim=(0, 1500), xticks=list(ns))
save(fig, "analise_exploratoria")

fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.35), layout="constrained")
ax = axs[0]
bars = ax.bar(NAMES, [metrics[k]["S"] for k in ORDER], color=COLORS, width=.68)
ax.axhline(metrics["authentic"]["S"], color="#59636e", ls="--", lw=1)
for b, k in zip(bars, ORDER):
    ax.text(b.get_x() + b.get_width()/2, b.get_height()+.015, number(metrics[k]["S"], 3), ha="center", fontsize=8)
ax.set(ylabel="S oficial", ylim=(0, .69), title="(a) Escore na validação")
ax = axs[1]
offsets = {"cnn": (5,-12), "vit": (5,3)}
for k, label, color in zip(ORDER, NAMES, COLORS):
    x = metrics[k]["authentic_false_positive_rate"] * 100
    y = metrics[k]["recall"] * 100
    ax.scatter(x, y, color=color, s=30)
    ax.annotate(label, (x,y), xytext=offsets.get(k,(5,3)), textcoords="offset points", fontsize=8)
ax.set(xlabel="Falsos positivos nas autênticas (%)", ylabel="Revocação nas forjadas (%)", xlim=(-4,66), ylim=(-7,96), title="(b) Cobertura e falsos positivos")
save(fig, "comparacao_baselines")

fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.25), layout="constrained")
for key, color in (("cnn", COLORS[4]), ("vit", COLORS[5])):
    history = histories[key]
    epochs = [r["epoch"] for r in history]
    axs[0].plot(epochs, [r["train_loss"] for r in history], color=color, label=f"{key.upper()} treino")
    axs[0].plot(epochs, [r["validation_loss"] for r in history], color=color, ls="--", label=f"{key.upper()} validação")
    axs[1].plot(epochs, [r["S"] for r in history], color=color, label=key.upper())
    best = max(history, key=lambda r:r["S"])
    axs[1].scatter(best["epoch"], best["S"], color=color, marker="*", s=80, zorder=4)
axs[0].set(xlabel="Época", ylabel="Perda BCE + Dice", title="(a) Treino e validação")
axs[0].legend(fontsize=7, ncol=2)
axs[1].axhline(metrics["authentic"]["S"], ls=":", color="#59636e", lw=1)
axs[1].set(xlabel="Época", ylabel="S com pós-processamento inicial", title="(b) Seleção dos checkpoints", ylim=(0,.51))
axs[1].legend(fontsize=8, loc="lower right")
save(fig, "curvas_treinamento")

fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.3), layout="constrained")
for ax, key in zip(axs, ("cnn", "vit")):
    grid = [r for r in searches[key] if r["grouping"] == "all"]
    thresholds = sorted({float(r["threshold"]) for r in grid})
    fractions = sorted({float(r["min_area_fraction"]) for r in grid})
    z = np.array([[next(float(r["S"]) for r in grid if float(r["threshold"]) == t and float(r["min_area_fraction"]) == a) for t in thresholds] for a in fractions])
    ax.imshow(z, cmap="Blues", vmin=.3, vmax=.6, aspect="auto")
    for i in range(len(fractions)):
        for j in range(len(thresholds)):
            ax.text(j,i,number(z[i,j],3),ha="center",va="center",fontsize=8,color="white" if z[i,j]>.49 else "#18334e")
    ax.set(xticks=range(len(thresholds)), xticklabels=[number(t,1) for t in thresholds], yticks=range(len(fractions)), yticklabels=[number(a*100,2) for a in fractions], xlabel="Limiar de probabilidade", ylabel="Área mínima por componente (%)", title=f"{key.upper()}: S com agrupamento global")
save(fig, "calibracao")

fig, axs = plt.subplots(2,3,figsize=(7.0,3.5),layout="constrained")
for ax,key,label in zip(axs.flat,ORDER,NAMES):
    matrix = np.array(metrics[key]["confusion_matrix"])
    ax.imshow(matrix,cmap="Blues",vmin=0,vmax=411)
    for i in range(2):
        for j in range(2):
            ax.text(j,i,str(matrix[i,j]),ha="center",va="center",fontsize=11,color="white" if matrix[i,j]>210 else "#18334e")
    ax.set(xticks=[0,1],yticks=[0,1],xticklabels=["Autêntica","Forjada"],yticklabels=["Autêntica","Forjada"],title=label)
    ax.tick_params(length=0)
save(fig,"matrizes_confusao")

# Tabelas em LaTeX: os números ficam vinculados aos resultados, sem redigitação.
parts = [r"\begin{tabular}{lrrrr}", r"\toprule Partição & Imagens & Autênticas & Forjadas & Proporção (\%)\\\midrule"]
for key,label in (("train","Treino"),("val","Validação"),("test","Teste")):
    p=split["partitions"][key]
    counts = [f"{p[k]:,}".replace(",", ".") for k in ("images", "authentic", "forged")]
    parts.append(label + " & " + " & ".join(counts) + " & " + number(p['fraction']*100) + r" \\")
parts += [r"\midrule Total & 5.128 & 2.377 & 2.751 & 100,00\\\bottomrule", r"\end{tabular}"]
(TAB/"particoes.tex").write_text("\n".join(parts),encoding="utf-8")
table = [r"\begin{tabular}{lrrrrrrrr}",r"\toprule Método & $S$ & Acur. & Prec. & Rev. & F1 & FP$_A$ & oF1$_D$ & oF1$_F$\\\midrule"]
for k,label in zip(ORDER,NAMES):
    m=metrics[k]
    vals=[number(m['S'],4)]+[number(m[x]*100,1) for x in ('accuracy','precision','recall','F1_image','authentic_false_positive_rate')]+[number(m[x],4) if m[x] is not None else '--' for x in ('oF1_detected_forged','oF1_all_forged')]
    table.append(label+' & '+' & '.join(vals)+r' \\')
table.extend([r"\bottomrule",r"\end{tabular}"])
(TAB/"resultados.tex").write_text('\n'.join(table),encoding='utf-8')
consolidated = [{"metodo":k,**{x:v for x,v in metrics[k].items() if not isinstance(v,(dict,list))}} for k in ORDER]
with (DATA/'metricas_consolidadas.csv').open('w',encoding='utf-8',newline='') as f:
    fields=list(dict.fromkeys(k for r in consolidated for k in r))
    writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader();writer.writerows(consolidated)
snapshot={"divisao":split,"eda":eda,"metricas":metrics,"treinamento":summaries,"fontes_sha256":{p.relative_to(ROOT).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(set(SOURCES))}}
(DATA/'estatisticas_relatorio.json').write_text(json.dumps(snapshot,indent=2,ensure_ascii=False),encoding='utf-8')
print('Geradas 5 figuras (PDF/PNG), tabelas e snapshots das fontes em',BASE)
