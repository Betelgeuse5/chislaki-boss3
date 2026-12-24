from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from sklearn.datasets import load_iris

root = Path(__file__).resolve().parent
data = root / "data"
tab = root / "tables"
pic = root / "plots"
for p in (data, tab, pic):
    p.mkdir(exist_ok=True)

colors = ["steelblue", "darkorange", "seagreen"]
plt.rcParams.update({"font.size": 11, "axes.titlesize": 12})


def show(t):
    print(t.to_string(), end="\n\n")


def table(t, name):
    t.round(8).to_csv(tab / f"{name}.csv")
    show(t.round(6))


def save(fig, name):
    fig.savefig(pic / f"{name}.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def html(fig, name):
    fig.update_layout(template="plotly_white", font_size=15)
    fig.write_html(pic / f"{name}.html", include_plotlyjs=True, full_html=True,
                   div_id=name, config={"displaylogo": False})


rng = np.random.default_rng(67)
a = rng.normal(0, 1, 1000)
b = rng.uniform(-3, 3, 1000)
c = np.r_[rng.normal(-2, 0.5, 500), rng.normal(2, 0.5, 500)]
rng.shuffle(c)
abc = pd.DataFrame({"A": a, "B": b, "C": c})
abc.to_csv(data / "abc.csv", index=False)


ds = load_iris(as_frame=True)
cols = ["sepal_length", "sepal_width", "petal_length", "petal_width"]
iris = ds.data.copy()
iris.columns = cols
iris["species"] = pd.array(ds.target_names[ds.target], dtype="string")
iris.to_csv(data / "iris.csv", index=False)

show(iris.head())
print("Размер Iris:", iris.shape)
show(pd.DataFrame({"Тип": iris.dtypes.astype(str), "Пропуски": iris.isna().sum()}))
num = iris.groupby("species").size()
show(pd.DataFrame({"Число растений": num, "Доля": num / len(iris)}))


def stats(x):
    t = pd.DataFrame({
        "n": x.count(), "min": x.min(), "max": x.max(),
        "mean": x.mean(), "median": x.median(), "std": x.std(ddof=1),
        "Q1": x.quantile(0.25), "Q3": x.quantile(0.75)
    })
    t["R"] = t["max"] - t["min"]
    t["IQR"] = t["Q3"] - t["Q1"]
    return t


g = iris.groupby("species")["petal_length"]
s1 = stats(abc)
s2 = stats(iris[cols])
s3 = stats(g)
table(s1, "abc")
table(s2, "iris")
table(s3, "petal_length")

v = np.sort(a)
print("Первые пять:", v[:5].round(6))
print("Последние пять:", v[-5:].round(6))
print("Максимум std:", s1["std"].idxmax(), round(s1["std"].max(), 6))
print("Максимум IQR:", s2["IQR"].idxmax(), round(s2["IQR"].max(), 6), "см")


edges = np.linspace(abc.min().min(), abc.max().max(), 21)
fig, ax = plt.subplots(1, 3, figsize=(11.5, 3.9), sharex=True, sharey=True,
                       layout="constrained")
fig.suptitle("Выборки A, B и C при общих границах интервалов")
for q, (k, x) in zip(ax, abc.items()):
    q.hist(x, bins=edges, color="lightsteelblue", edgecolor="white")
    q.axvline(x.mean(), ymax=0.78, color="firebrick", lw=2, label=f"Среднее {x.mean():.4f}")
    q.axvline(x.median(), ymax=0.78, color="black", ls="--", label=f"Медиана {x.median():.4f}")
    q.set(title=k, xlabel="Значение", xlim=(edges[0], edges[-1]))
    q.margins(y=0.4)
    q.legend(loc="upper center", framealpha=1, fontsize=10)
ax[0].set_ylabel("Число наблюдений")
save(fig, "hist")
show(pd.DataFrame({"От −1 до 1": abc.abs().le(1).sum()}))


fig, ax = plt.subplots(1, 3, figsize=(11.5, 3.5), sharex=True, layout="constrained")
fig.suptitle("Выборка C при разном числе интервалов")
for q, k in zip(ax, [5, 15, 40]):
    q.hist(c, bins=k, range=(c.min(), c.max()), color="steelblue", edgecolor="white")
    q.set(title=f"{k} интервалов", xlabel="Значение", xlim=(c.min(), c.max()))
ax[0].set_ylabel("Число наблюдений")
save(fig, "bins")
print("Частоты для 5 интервалов:", np.histogram(c, bins=5)[0])


fig, ax = plt.subplots(figsize=(4.8, 3.4), layout="constrained")
bars = ax.bar(num.index, num, width=0.65, color=colors)
ax.bar_label(bars, labels=[f"{v} ({v / len(iris):.1%})" for v in num], padding=4)
ax.set(title="Число растений по видам", xlabel="Вид ириса", ylabel="Число растений",
       ylim=(0, num.max() * 1.2))
save(fig, "species")


groups = {k: x.to_numpy() for k, x in g}
fig, ax = plt.subplots(figsize=(4.8, 3.4), layout="constrained")
ax.boxplot(list(groups.values()), whis=1.5, widths=0.5,
           medianprops={"color": "firebrick", "linewidth": 2})
ax.set_xticks(range(1, len(groups) + 1), list(groups))
ax.set(title="Длина лепестка по видам", xlabel="Вид ириса", ylabel="Длина лепестка, см")
save(fig, "box")


fig, ax = plt.subplots(figsize=(7.6, 4), layout="constrained")
web = go.Figure()
xl = "Длина лепестка, см"
yl = "Ширина лепестка, см"
title = "Длина и ширина лепестка у трёх видов ирисов"
for (k, t), col, mark, sym in zip(iris.groupby("species"), colors, ["o", "s", "x"],
                                 ["circle", "square", "x"]):
    x, y = t["petal_length"], t["petal_width"]
    ax.scatter(x, y, marker=mark, color=col, label=k, alpha=0.75, s=38)
    web.add_scatter(x=x, y=y, name=k, mode="markers",
                    marker=dict(color=col, size=10, symbol=sym, opacity=0.75),
                    hovertemplate="%{x:.1f} см × %{y:.1f} см<extra>%{fullData.name}</extra>")
ax.set(title=title, xlabel=xl, ylabel=yl)
ax.legend()
save(fig, "scatter")
web.update_layout(title=title, xaxis_title=xl, yaxis_title=yl, legend_title="Вид ириса")
html(web, "scatter")

show(iris.groupby("species")[["petal_length", "petal_width"]].agg(["min", "max"]))
pairs = pd.crosstab([iris["petal_length"], iris["petal_width"]], iris["species"])
show(pairs[pairs.gt(0).sum(axis=1) > 1])
w = iris.loc[(iris["species"] == "setosa") & (iris["petal_length"] == 1.5), "petal_width"]
print("Ширина при длине 1,5 см у setosa:", w.min(), "—", w.max(), "см")


r = iris[cols].corr(method="pearson")
table(r, "corr")
title = "Корреляции Пирсона между измерениями Iris"
fig, ax = plt.subplots(figsize=(7.6, 4.2), layout="constrained")
im = ax.imshow(r, vmin=-1, vmax=1, cmap="RdBu", aspect="auto")
ax.set_xticks(range(4), cols)
ax.set_yticks(range(4), cols)
ax.set(title=title, xlabel="Признак", ylabel="Признак")
for i in range(4):
    for j in range(4):
        v = r.iloc[i, j]
        ax.text(j, i, f"{v:.2f}", ha="center", va="center",
                color="white" if abs(v) > 0.6 else "black")
fig.colorbar(im, ax=ax, label="Коэффициент r")
save(fig, "corr")

web = go.Figure(go.Heatmap(
    z=r.to_numpy(), x=cols, y=cols, zmin=-1, zmax=1, colorscale="RdBu",
    texttemplate="%{z:.2f}", textfont_size=16, colorbar_title="r",
    hovertemplate="%{x} и %{y}<br>r = %{z:.6f}<extra></extra>"
))
web.update_layout(title=title, xaxis_title="Признак", yaxis_title="Признак")
web.update_yaxes(autorange="reversed", automargin=True)
html(web, "corr")


upper = np.triu(np.ones(r.shape, dtype=bool), k=1)
i, j = r.where(upper).stack().abs().idxmax()
print(i, j, "r =", round(r.loc[i, j], 6))


def ecdf(d, title, xl, name, cut=None):
    fig, ax = plt.subplots(figsize=(8, 4.1), layout="constrained")
    web = go.Figure()
    lo = min(x.min() for x in d.values()) - 0.3
    hi = max(x.max() for x in d.values()) + 0.3
    rows = []
    ax.axhline(0.5, color="grey", ls="--", lw=1)
    web.add_hline(y=0.5, line_dash="dash", line_color="grey", line_width=1)
    if cut is not None:
        ax.axvline(cut, color="grey", ls="--", lw=1)
        web.add_vline(x=cut, line_dash="dash", line_color="grey", line_width=1)

    for (k, x), col in zip(d.items(), colors):
        u, cnt = np.unique(x, return_counts=True)
        xx = np.r_[lo, u, hi]
        yy = np.r_[0, cnt.cumsum() / len(x), 1]
        m = np.median(x)
        f = (x <= m).mean()
        rows.append([k, m, (x < m).mean(), f])
        label = f"{k}, Me = {m:.3f}"
        ax.step(xx, yy, where="post", label=label, color=col, lw=1.8, clip_on=False)
        ax.vlines(m, 0, f, ls=":", color=col, lw=1)
        ax.plot(m, f, "o", color=col, ms=5)
        web.add_scatter(x=xx, y=yy, name=label, mode="lines", legendgroup=k,
                        line=dict(color=col, shape="hv", simplify=False),
                        hovertemplate="x = %{x:.4f}<br>F(x) = %{y:.3f}<extra>" + k + "</extra>")
        web.add_scatter(x=[m, m], y=[0, f], mode="lines+markers", legendgroup=k,
                        line=dict(color=col, dash="dot", width=1), showlegend=False,
                        marker=dict(size=[0, 9], color=col), hoverinfo="skip")
    yl = "Накопленная доля"
    fig.suptitle(title)
    ax.set(xlabel=xl, ylabel=yl, xlim=(lo, hi), ylim=(0, 1))
    ax.spines[["top", "bottom"]].set_visible(False)
    ax.set_yticks(np.linspace(0, 1, 11))
    ax.grid(axis="y", alpha=0.2)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1), ncol=3, frameon=False, fontsize=10)
    save(fig, name)
    web.update_layout(title=title, xaxis_title=xl, yaxis_title=yl, legend_orientation="h")
    web.update_xaxes(range=[lo, hi])
    web.update_yaxes(range=[0, 1], dtick=0.1)
    html(web, name)
    show(pd.DataFrame(rows, columns=["Выборка", "Me", "F(Me−)", "F(Me)"]).set_index("Выборка"))


ecdf(dict(abc.items()), "Эмпирические функции распределения A, B и C",
     "Значение", "ecdf_abc")
print("Два центральных значения C:", np.sort(c)[499:501].round(6))

ecdf(groups, "Эмпирические функции распределения длины лепестка",
     "Длина лепестка, см", "ecdf_iris", cut=4)


le = iris["petal_length"].le(4).groupby(iris["species"])
share = pd.DataFrame({"n": le.size(), "≤ 4 см": le.sum(), "Доля": le.mean()})
table(share, "up_to_4")
print("Ровно 4 см у versicolor:", (groups["versicolor"] == 4).sum())


x = groups["setosa"]
n = len(x)
src = pd.Series({"mean": x.mean(), "median": np.median(x)})
print("setosa, n =", n)
show(src.round(4))

z = rng.choice(x, size=(1000, n), replace=True)
boot = pd.DataFrame({"mean": z.mean(axis=1), "median": np.median(z, axis=1)})
boot.to_csv(data / "bootstrap.csv", index=False, float_format="%.8g")
show(boot.head())

res = stats(boot)
res.insert(0, "original", src)
table(res, "bootstrap")
show(boot["median"].value_counts().sort_index())
ratio = res.loc["median", "std"] / res.loc["mean", "std"]
print("Отношение стандартных отклонений:", round(ratio, 2))


fig, ax = plt.subplots(1, 2, figsize=(9.5, 3.8), sharex=True, layout="constrained")
fig.suptitle("Длина лепестка setosa в 1000 бутстреп-выборках")
bins = np.arange(1.345, 1.556, 0.01)
for q, k, title in zip(ax, boot, ["Среднее", "Медиана"]):
    q.hist(boot[k], bins=bins, color="lightsteelblue", edgecolor="white")
    q.axvline(src[k], ymax=0.85, color="firebrick", lw=2, label=f"Исходное значение {src[k]:.3f} см")
    q.set(title=title, xlabel="Длина лепестка, см", ylabel="Число выборок")
    q.set_xticks([1.35, 1.40, 1.45, 1.50, 1.55])
    q.margins(y=0.25)
    q.legend(loc="upper center", framealpha=1, fontsize=10)
save(fig, "bootstrap")
