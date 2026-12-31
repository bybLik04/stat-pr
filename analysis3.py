from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats as st
import statsmodels.api as sm
from statsmodels.tsa.stattools import acf, adfuller
from statsmodels.stats.diagnostic import acorr_ljungbox

# Данные Всемирного банка, показатель SP.DYN.LE00.IN
data_file = Path(__file__).with_name("portugal.csv")
data = pd.read_csv(data_file)
data = data.sort_values("year")
y = data["life"].to_numpy()
years = data["year"].to_numpy()
t = years - years[0]
dy = np.diff(y)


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


for label, v in [("Уровни", y), ("Приросты", dy)]:
    print(label, "автокорреляции и тест Дики — Фуллера")
    print(acf(v, nlags=10), adfuller(v, maxlag=3, autolag="AIC")[:3])
print(st.kendalltau(t, y))
# Линейная и квадратичная модели
for k in [1, 2]:
    model = sm.OLS(y, np.vander(t, k + 1, increasing=True)).fit()
    r = model.resid
    print("Степень", k, "Коэффициенты", model.params)
    print("R²", model.rsquared, "AIC", model.aic, "RMSE", np.mean(r**2) ** 0.5)
    print(acorr_ljungbox(r, lags=[5]), st.shapiro(r))
    print("Среднее остатков", r.mean(), "АКФ", acf(r, nlags=8))
q = np.percentile(dy, [25, 75])
bounds = q + np.array([-1, 1]) * 1.5 * np.diff(q)
print(
    bounds, [(i, j) for i, j in zip(years[1:], dy) if not bounds[0] <= j <= bounds[1]]
)

plt.figure(figsize=(8, 4))
plt.bar(years, y, color="#a3c7ce", label="Наблюдения")
for k, c in [(3, blue), (5, red)]:
    ma = data.life.rolling(k, center=True).mean()
    print(k, np.mean(abs(ma[2:-2] - y[2:-2])), ma.iloc[-4:])
    plt.plot(
        years,
        ma,
        color=c,
        label=f"Средняя за {k} года" if k == 3 else "Средняя за 5 лет",
    )
plt.ylim(72, 84)
save_plot("series", "Год", "Ожидаемая длительность жизни, лет")

plt.figure(figsize=(8, 3.4))
for v, j, c, name in [(y, -0.18, blue, "Уровни"), (dy, 0.18, red, "Приросты")]:
    plt.bar(np.arange(1, 11) + j, acf(v, nlags=10)[1:], 0.36, color=c, label=name)
for h in [-1, 1]:
    plt.axhline(h * 1.96 / np.sqrt(33), ls="--", color="grey")
plt.xticks(range(1, 11))
save_plot("acf", "Лаг, лет", "Автокорреляция")

plt.figure(figsize=(8, 3.4))
plt.scatter(years, y, s=20, color=blue, label="Наблюдения")
plt.plot(years, model.fittedvalues, color=red, label="Квадратичный тренд")
plt.plot(
    years,
    np.polyval(np.polyfit(t, y, 1), t),
    "--",
    color="#45506b",
    label="Линейный тренд",
)
save_plot("trend", "Год", "Продолжительность жизни, лет")
print(model.outlier_test(method="bonf")[abs(r).argmax()])
print(years[abs(r).argmax()], r[abs(r).argmax()])

plt.figure(figsize=(9, 4.5))
plt.plot(years, y, "o-", color=blue, label="Португалия")
save_plot("orig", "Год", "Продолжительность жизни, лет")

plt.figure(figsize=(9, 4.5))
plt.bar(years, r, color=np.where(r > 0, blue, red), label="Остаток модели")
plt.axhline(0, color="black", lw=0.8)
save_plot("resid", "Год", "Отклонение от тренда, лет")
print(np.mean(abs(r)), np.mean(abs(r / y)) * 100)
print(
    pd.DataFrame(
        {
            "Год": years,
            "Уровень": y,
            "Прирост": data.life.diff(),
            "Средняя 3": data.life.rolling(3, center=True).mean(),
            "Средняя 5": data.life.rolling(5, center=True).mean(),
            "Остаток": r,
        }
    )
)
