import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# =========================
# 1. GENEROWANIE DANYCH
# =========================

np.random.seed(42)

n = 2000
dzielnice = ["Mokotów", "Wola", "Śródmieście", "Praga-Południe", "Ursynów",
             "Bemowo", "Białołęka", "Targówek", "Bielany", "Ochota", "Wilanów"]

multiplikator_dzielnicy = {
    "Mokotów": 1.15, "Wola": 1.10, "Śródmieście": 1.40, "Praga-Południe": 0.90,
    "Ursynów": 1.00, "Bemowo": 0.95, "Białołęka": 0.85, "Targówek": 0.88,
    "Bielany": 0.95, "Ochota": 1.05, "Wilanów": 1.20
}

dzielnica = np.random.choice(dzielnice, n)
metraz = np.clip(np.random.normal(55, 22, n), 18, 180)
pokoje = np.clip(np.round(metraz / 18 + np.random.normal(0, 0.5, n)), 1, 6).astype(int)
pietro = np.random.randint(0, 12, n)

rok_budowy = np.random.choice(
    list(range(1950, 2025)),
    n,
    p=np.linspace(0.5, 2, 75) / np.linspace(0.5, 2, 75).sum()
)

ma_balkon = np.random.choice([True, False], n, p=[0.75, 0.25])
ma_miejsce_parkingowe = np.random.choice([True, False], n, p=[0.45, 0.55])
odleglosc_od_centrum = np.clip(np.random.gamma(2.5, 2.5, n), 0.5, 25)

cena_za_m2 = (
    14000
    * np.array([multiplikator_dzielnicy[d] for d in dzielnica])
    * (1 + 0.005 * (rok_budowy - 1980))
    * (1 - 0.015 * odleglosc_od_centrum)
    * (1 + 0.05 * ma_balkon)
    * (1 + 0.08 * ma_miejsce_parkingowe)
    + np.random.normal(0, 1500, n)
)

cena = (cena_za_m2 * metraz).round(0)

df = pd.DataFrame({
    "id_oferty": range(10001, 10001 + n),
    "dzielnica": dzielnica,
    "metraz_m2": metraz.round(1),
    "liczba_pokoi": pokoje,
    "pietro": pietro,
    "rok_budowy": rok_budowy,
    "ma_balkon": ma_balkon,
    "ma_miejsce_parkingowe": ma_miejsce_parkingowe,
    "odleglosc_od_centrum_km": odleglosc_od_centrum.round(2),
    "cena_pln": cena
})

outlier_idx = np.random.choice(df.index, 30, replace=False)
df.loc[outlier_idx[:10], "cena_pln"] *= np.random.uniform(5, 12, 10)
df.loc[outlier_idx[10:20], "cena_pln"] *= np.random.uniform(0.05, 0.2, 10)
df.loc[outlier_idx[20:25], "metraz_m2"] = np.random.uniform(300, 600, 5)
df.loc[outlier_idx[25:30], "rok_budowy"] = np.random.choice([1800, 1850, 2050, 2099], 5)

df.to_csv("mieszkania_warszawa.csv", index=False)
print("Wygenerowano plik mieszkania_warszawa.csv")


# =========================
# 2. WCZYTANIE I EKSPLORACJA
# =========================

df = pd.read_csv("mieszkania_warszawa.csv")

print("\nSHAPE:")
print(df.shape)

print("\nINFO:")
print(df.info())

print("\nDESCRIBE:")
print(df.describe())

print("\nBRAKI DANYCH:")
print(df.isnull().sum())

# Komentarz:
# W danych widać podejrzane wartości:
# - bardzo wysokie i bardzo niskie ceny mieszkań,
# - bardzo duże metraże powyżej 300 m2,
# - nielogiczne lata budowy: przed 1900 lub po 2026,
# - rozkład ceny jest prawdopodobnie prawostronnie skośny,
# - występują outliery wpływające na średnią.


# =========================
# 3. STATYSTYKI OPISOWE
# =========================

print("\nSTATYSTYKI DLA CENA_PLN:")
print("Średnia:", df["cena_pln"].mean())
print("Mediana:", df["cena_pln"].median())
print("Odchylenie standardowe:", df["cena_pln"].std())
print("Skewness:", df["cena_pln"].skew())
print("Kurtosis:", df["cena_pln"].kurtosis())

# Komentarz:
# Dodatni skewness oznacza, że rozkład ceny jest prawostronnie skośny,
# czyli część bardzo drogich mieszkań zawyża średnią.

q1 = df["metraz_m2"].quantile(0.25)
q3 = df["metraz_m2"].quantile(0.75)
iqr = q3 - q1

print("\nMETRAŻ:")
print("Q1:", q1)
print("Q3:", q3)
print("IQR:", iqr)

print("\nLICZBA UNIKALNYCH DZIELNIC:")
print(df["dzielnica"].nunique())

print("\nLICZBA OFERT W DZIELNICACH:")
print(df["dzielnica"].value_counts())


# =========================
# 4. ANALIZA POJEDYNCZYCH ZMIENNYCH
# =========================

sns.histplot(df["cena_pln"], kde=True)
plt.title("Histogram i KDE dla ceny mieszkań")
plt.xlabel("Cena PLN")
plt.ylabel("Liczba ofert")
plt.tight_layout()
plt.show()

sns.histplot(df["metraz_m2"], kde=True)
plt.title("Histogram i KDE dla metrażu")
plt.xlabel("Metraż m2")
plt.ylabel("Liczba ofert")
plt.tight_layout()
plt.show()

sns.boxplot(y=df["cena_pln"])
plt.title("Boxplot ceny mieszkań")
plt.ylabel("Cena PLN")
plt.tight_layout()
plt.show()

dzielnice_count = df["dzielnica"].value_counts()

sns.barplot(x=dzielnice_count.values, y=dzielnice_count.index)
plt.title("Liczba ofert w każdej dzielnicy")
plt.xlabel("Liczba ofert")
plt.ylabel("Dzielnica")
plt.tight_layout()
plt.show()


# =========================
# 5. ANALIZA ZALEŻNOŚCI
# =========================

df_corr = df.copy()
df_corr["ma_balkon"] = df_corr["ma_balkon"].astype(int)
df_corr["ma_miejsce_parkingowe"] = df_corr["ma_miejsce_parkingowe"].astype(int)

corr = df_corr.select_dtypes(include="number").corr()

sns.heatmap(corr, annot=True, cmap="coolwarm")
plt.title("Macierz korelacji")
plt.tight_layout()
plt.show()

print("\nKorelacja z ceną:")
print(corr["cena_pln"].sort_values(ascending=False))

# Najsilniej z ceną zwykle koreluje metraż, ponieważ większe mieszkania są droższe.

sns.scatterplot(data=df, x="metraz_m2", y="cena_pln", hue="dzielnica")
plt.title("Metraż vs cena mieszkania")
plt.xlabel("Metraż m2")
plt.ylabel("Cena PLN")
plt.tight_layout()
plt.show()

df["cena_pln_per_m2"] = df["cena_pln"] / df["metraz_m2"]

sns.boxplot(data=df, x="dzielnica", y="cena_pln_per_m2")
plt.title("Cena za m2 w podziale na dzielnice")
plt.xlabel("Dzielnica")
plt.ylabel("Cena za m2")
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

print("\nŚrednia cena za m2 według dzielnic:")
print(df.groupby("dzielnica")["cena_pln_per_m2"].mean().sort_values(ascending=False))


# =========================
# 6. DETEKCJA OUTLIERÓW
# =========================

# IQR dla ceny
q1_cena = df["cena_pln"].quantile(0.25)
q3_cena = df["cena_pln"].quantile(0.75)
iqr_cena = q3_cena - q1_cena

lower_cena = q1_cena - 1.5 * iqr_cena
upper_cena = q3_cena + 1.5 * iqr_cena

outliers_iqr = df[(df["cena_pln"] < lower_cena) | (df["cena_pln"] > upper_cena)]

# Z-score
z_scores = (df["cena_pln"] - df["cena_pln"].mean()) / df["cena_pln"].std()
outliers_z = df[abs(z_scores) > 3]

# Modified Z-score
median_cena = df["cena_pln"].median()
mad_cena = np.median(np.abs(df["cena_pln"] - median_cena))
modified_z = 0.6745 * (df["cena_pln"] - median_cena) / mad_cena
outliers_mod_z = df[abs(modified_z) > 3.5]

print("\nOUTLIERY CENA_PLN:")
print("IQR:", len(outliers_iqr))
print("Z-score:", len(outliers_z))
print("Modified Z-score:", len(outliers_mod_z))

# Outliery metrażu
q1_m = df["metraz_m2"].quantile(0.25)
q3_m = df["metraz_m2"].quantile(0.75)
iqr_m = q3_m - q1_m

lower_m = q1_m - 1.5 * iqr_m
upper_m = q3_m + 1.5 * iqr_m

outliers_metraz = df[(df["metraz_m2"] < lower_m) | (df["metraz_m2"] > upper_m)]

print("\nOUTLIERY METRAŻU METODĄ IQR:")
print(len(outliers_metraz))

print("\nTop 5 największych metraży:")
print(df.sort_values("metraz_m2", ascending=False).head(5))

# Bzdurne lata budowy
bledne_lata = df[(df["rok_budowy"] < 1900) | (df["rok_budowy"] > 2026)]

print("\nBłędne lata budowy:")
print(bledne_lata)


# =========================
# 7. CZYSZCZENIE
# =========================

df_clean = df[(df["rok_budowy"] >= 1900) & (df["rok_budowy"] <= 2026)].copy()

p1 = df_clean["cena_pln"].quantile(0.01)
p99 = df_clean["cena_pln"].quantile(0.99)

df_clean["cena_pln_capped"] = df_clean["cena_pln"].clip(lower=p1, upper=p99)

df_clean["cena_pln_log"] = np.log1p(df_clean["cena_pln"])

print("\nSkewness przed logarytmowaniem:")
print(df_clean["cena_pln"].skew())

print("\nSkewness po logarytmowaniu:")
print(df_clean["cena_pln_log"].skew())

plt.hist(df_clean["cena_pln"], bins=40)
plt.title("Cena PLN przed logarytmowaniem")
plt.xlabel("Cena PLN")
plt.ylabel("Liczba ofert")
plt.tight_layout()
plt.show()

plt.hist(df_clean["cena_pln_log"], bins=40)
plt.title("Cena PLN po logarytmowaniu")
plt.xlabel("Log ceny")
plt.ylabel("Liczba ofert")
plt.tight_layout()
plt.show()


# =========================
# 8. WNIOSKI
# =========================

print("\nWNIOSKI:")
print("1. Cena mieszkań jest silnie prawostronnie skośna, ponieważ występują bardzo drogie oferty.")
print("2. Metraż jest jedną z najważniejszych zmiennych wpływających na cenę całkowitą mieszkania.")
print("3. Cena za m2 różni się między dzielnicami — najwyższe wartości zwykle mają droższe lokalizacje.")
print("4. W zbiorze znajdują się outliery: skrajne ceny, ogromne metraże oraz błędne lata budowy.")
print("5. Logarytmowanie ceny zmniejsza skośność rozkładu i ułatwia dalszą analizę.")

df_clean.to_csv("mieszkania_warszawa_clean.csv", index=False)
print("\nZapisano plik mieszkania_warszawa_clean.csv")