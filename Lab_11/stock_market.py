# Автор коду - Скицко Руслан Сергійович, гр. 642П, вар. 20
# Лабораторна робота 11 ІМОВІРНІСНИЙ ПІДХІД ДО ОБРОБКИ ПОСЛІДОВНИХ ДАНИХ
#**************************************************

print('Робота 11.7 "Аналіз біржового ринку"')
print('Виконав: ст. гр. 642П Скицко Руслан Сергійович, вар. 20')
print('*********************************************')

import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import yfinance as yf
from hmmlearn.hmm import GaussianHMM
from sklearn.preprocessing import StandardScaler

ticker = "INTC"
start = "1970-09-04"
end = "2016-05-17"

# --- 1. Завантаження даних ---
stock_data = yf.download(ticker, start=start, end=end, auto_adjust=False, progress=False)
if stock_data.empty:
    raise RuntimeError("Дані не завантажені!")

close_series = stock_data['Close'].dropna()
vol_series = stock_data['Volume'].dropna()
common_index = close_series.index.intersection(vol_series.index)
close_series = close_series.loc[common_index]
vol_series = vol_series.loc[common_index]

# --- 2. Формування вхідних даних ---
diff_percentages = 100.0 * close_series.pct_change().iloc[1:].to_numpy()
volumes = vol_series.iloc[1:].to_numpy()
training_data = np.column_stack([diff_percentages, volumes])

# Масштабування для стабільності HMM
scaler = StandardScaler()
training_data_scaled = scaler.fit_transform(training_data)

# --- 3. Навчання HMM ---
hmm = GaussianHMM(n_components=4, covariance_type='diag', n_iter=1000, random_state=42)
with warnings.catch_warnings():
    warnings.simplefilter('ignore')
    hmm.fit(training_data_scaled)

hidden_states = hmm.predict(training_data_scaled)

# --- 4. Графік станів ---
plt.figure(figsize=(14, 6))
plt.title(f"INTC – приховані стани ринку (HMM, {hmm.n_components} станів)")
colors = ["blue", "green", "orange", "red", "purple", "brown"]

for state in range(hmm.n_components):
    mask = hidden_states == state
    plt.plot(close_series.index[1:][mask],
             diff_percentages[mask],
             ".", label=f"Стан {state}", color=colors[state])

plt.axhline(0, color='black', lw=0.7)
plt.legend()
plt.ylabel("Зміна ціни, %")
plt.xlabel("Дата")
# Підпис вікон графіків
for num in plt.get_fignums():
    plt.figure(num).canvas.manager.set_window_title('Скицко Руслан Сергійович, 642П, 20 варіант')
plt.show()

# --- 5. Аналіз характеристик станів ---
means = scaler.inverse_transform(hmm.means_)  # (n_components, n_features)

covars = np.asarray(hmm.covars_)
# Якщо covars_ має форму (n_components, n_features, n_features) -> беремо тільки діагоналі
if covars.ndim == 3:
    vars_ = np.array([np.diag(c) for c in covars])
else:
    vars_ = covars  # якщо форма вже (n_components, n_features)

# Повертаємо дисперсії у вихідний масштаб
vars_original_scale = vars_ * (scaler.scale_ ** 2)
stds = np.sqrt(vars_original_scale)

print("\nДіагностика форм масивів:")
print("means.shape:", means.shape)
print("vars_.shape:", vars_.shape)
print("stds.shape:", stds.shape)

n_components = means.shape[0]

state_stats = pd.DataFrame({
    "Середня зміна ціни (%)": means[:, 0],
    "Std зміни ціни": stds[:, 0],
    "Середній обсяг": means[:, 1],
    "Std обсягу": stds[:, 1]
}, index=[f"Стан {i}" for i in range(n_components)])

print("\nХарактеристики прихованих станів:\n")
print(state_stats)

# --- 6. Візуалізація середніх значень ---
fig, axes = plt.subplots(1, 2, figsize=(12, 4))

# Середні зміни ціни
axes[0].bar(range(hmm.n_components), means[:, 0], yerr=stds[:, 0],
            color=colors[:hmm.n_components], alpha=0.7, capsize=5)
axes[0].axhline(0, color='black', lw=0.8)
axes[0].set_title("Середня денна зміна ціни (%) по станах")
axes[0].set_xlabel("Стан")
axes[0].set_ylabel("Δ%")

# Середні обсяги
axes[1].bar(range(hmm.n_components), means[:, 1], yerr=stds[:, 1],
            color=colors[:hmm.n_components], alpha=0.7, capsize=5)
axes[1].set_title("Середній обсяг торгів по станах")
axes[1].set_xlabel("Стан")
axes[1].set_ylabel("Volume")

plt.tight_layout()
# Підпис вікон графіків
for num in plt.get_fignums():
    plt.figure(num).canvas.manager.set_window_title('Скицко Руслан Сергійович, 642П, 20 варіант')
plt.show()
