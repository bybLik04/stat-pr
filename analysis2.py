from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats as st
from statsmodels.stats.multitest import multipletests

# Данные Всемирного банка, показатель SP.DYN.LE00.IN
data_file = Path(__file__).with_name("regions_2023.csv")
data = pd.read_csv(data_file)
data = data.sort_values("life")
a = data.loc[data["region"] == "ECS", "life"].to_numpy()
b = data.loc[data["region"] == "SSF", "life"].to_numpy()
print(data.groupby("region")["life"].describe())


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


tests = [
    st.shapiro(a),
    st.shapiro(b),
    st.levene(a, b, center="median"),
    st.ttest_ind(a, b, equal_var=False, alternative="two-sided"),
    st.mannwhitneyu(a, b, alternative="two-sided", method="asymptotic"),
    st.ks_2samp(a, b, alternative="two-sided", method="exact"),
    st.cramervonmises_2samp(a, b, method="asymptotic"),
]
names = [
    "Шапиро — Уилка (ECS)",
    "Шапиро — Уилка (SSF)",
    "Левена",
    "Уэлча",
    "Манна — Уитни",
    "Колмогорова — Смирнова",
    "Крамера — фон Мизеса",
]
p_values = [test.pvalue for test in tests]
adjusted = multipletests(p_values, method="holm")[1]
print(
    pd.DataFrame(
        {
            "Критерий": names,
            "Статистика": [test.statistic for test in tests],
            "p": p_values,
            "p по Холму": adjusted,
        }
    )
)
print("Разность средних", a.mean() - b.mean())
print("95% доверительный интервал", tests[3].confidence_interval())
print("Доля пар A > B", tests[4].statistic / (len(a) * len(b)))
bins = np.arange(50, 91, 5)
print(np.histogram(a, bins), np.histogram(b, bins))

plt.figure(figsize=(8, 3.6))
plt.hist(
    [a, b],
    bins=bins,
    label=["Европа и Центральная Азия", "Африка к югу от Сахары"],
    color=[blue, red],
)
save_plot("groups", "Ожидаемая продолжительность жизни, лет", "Число наблюдений")

# Проверка с перестановками меток с учётом совпадающих значений
pool = np.sort(np.r_[a, b])
ends = np.r_[np.diff(pool) > 0, True]
rng = np.random.default_rng(123)
hits = 0
for _ in range(9999):
    labels = rng.permutation(np.arange(len(pool)) < len(a))
    delta = np.cumsum(labels / len(a) - (~labels) / len(b))
    hits += np.max(abs(delta[ends])) >= tests[5].statistic - 1e-10
print("Перестановочное p для D:", (1 + hits) / 10000)

plt.figure(figsize=(8, 4))
plt.boxplot(
    [a, b],
    tick_labels=["Европа и Центральная Азия", "Африка к югу от Сахары"],
    label="Межквартильный интервал",
)
save_plot("box2", "Регион", "Продолжительность жизни, лет")

plt.figure(figsize=(8, 4))
for v, c, nm in [(a, blue, "Группа A"), (b, red, "Группа B")]:
    plt.step(
        np.r_[50, v, 90],
        np.r_[0, np.arange(1, len(v) + 1) / len(v), 1],
        where="post",
        color=c,
        label=nm,
    )
save_plot("dist2", "Продолжительность жизни, лет", "Накопленная доля")
