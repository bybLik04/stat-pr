from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats as st
from scipy.optimize import minimize

# Данные Всемирного банка, показатель SP.DYN.LE00.IN
data_file = Path(__file__).with_name("world.csv")
data = pd.read_csv(data_file)
# Оставляем страны и территории, исключая сводные строки.
data = data.dropna(subset=["region", "life"]).sort_values("life")
x = data["life"].to_numpy()
a = data.loc[data["region"] == "ECS", "life"].to_numpy()
b = data.loc[data["region"] == "SSF", "life"].to_numpy()


plt.rcParams.update(
    {"font.size": 11, "axes.spines.top": False, "axes.spines.right": False}
)
blue, red = "#14677a", "#b34c22"


def save_plot(name, xlabel, ylabel):
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.legend(fontsize=9)
    plt.grid(axis="y", alpha=0.2)
    plt.tight_layout()
    plt.savefig(name + ".png", dpi=200)
    plt.show()
    plt.close()


print(data.head(), data.tail())
# Описательная статистика
for label, v in [
    ("Все территории", x),
    ("Европа и Центральная Азия", a),
    ("Африка к югу от Сахары", b),
]:
    print(label, "n, среднее, СКО, дисперсия, квантили, асимметрия, эксцесс")
    print(
        len(v),
        np.mean(v),
        np.std(v, ddof=1),
        np.var(v, ddof=1),
        np.percentile(v, [0, 25, 50, 75, 100]),
        st.skew(v, bias=False),
        st.kurtosis(v, bias=False),
    )
n = len(x)
mu = x.mean()
s = x.std(ddof=1)
print(st.shapiro(x))
print(
    "Коэффициент вариации и 95% интервал среднего",
    s / mu,
    st.t.interval(0.95, n - 1, loc=mu, scale=s / np.sqrt(n)),
)

# Бутстреп для СКО и медианы
z = np.random.default_rng(42).choice(x, (10000, n))
print(
    "Интервалы СКО и медианы",
    np.percentile(z.std(axis=1, ddof=1), [2.5, 97.5]),
    np.percentile(np.median(z, axis=1), [2.5, 97.5]),
)
# Оценка параметров по сгруппированным данным методом минимума χ²

edges = np.r_[-np.inf, 60:85:3, np.inf]
obs = np.histogram(x, edges)[0]


def expected(par):
    return n * np.diff(st.norm.cdf(edges, *par))


def loss(par):
    e = expected(par)
    return np.sum((obs - e) ** 2 / e)


fit = minimize(loss, [mu, s], bounds=[(55, 85), (3, 20)])
e = expected(fit.x)
print("Параметры модели", fit.x)
print(pd.DataFrame({"Частота": obs, "Ожидание": e}))
print(st.chisquare(obs, e, ddof=2))

plt.figure(figsize=(8, 3.45))
plt.hist(
    x,
    bins=np.arange(50, 90, 2),
    density=True,
    color=blue,
    alpha=0.75,
    label="Гистограмма",
)
u = np.linspace(48, 92, 300)
plt.plot(u, st.gaussian_kde(x)(u), color=red, label="Ядерная оценка")
plt.plot(u, st.norm.pdf(u, *fit.x), "--", color="#222844", label="Нормальная модель")
save_plot("hist", "Ожидаемая продолжительность жизни, лет", "Плотность, 1/год")

plt.figure(figsize=(8, 3))
plt.boxplot(
    [x, a, b],
    orientation="horizontal",
    tick_labels=["Все", "ECS", "SSF"],
    medianprops={"color": red, "linewidth": 2},
    label="Интервал Q1–Q3",
)
save_plot("box", "Ожидаемая продолжительность жизни, лет", "Группа")
# Дополнительная проверка и диаграммы
print(
    np.histogram(x, np.arange(54, 89, 2)),
    np.mean(abs(x - x.mean())),
    np.mean(x[1:-1]),
    np.std(x[1:-1], ddof=1),
    np.mean(x**2) ** 0.5,
)
print(data.groupby("region").life.agg(["count", "mean", "median", "std"]))

plt.figure(figsize=(9, 5))
v = pd.concat([data.head(10), data.tail(10)])
plt.bar(v.iso, v.life, color=[red] * 10 + [blue] * 10, label="Наблюдаемое значение")
plt.xticks(rotation=60)
plt.axhline(mu, color="black", ls="--", label="Среднее по 217 территориям")
save_plot("tails", "Код территории", "Продолжительность жизни, лет")
