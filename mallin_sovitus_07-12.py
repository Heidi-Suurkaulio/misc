# -*- coding: utf-8 -*-
"""
Spyder Editor
Datan esikäsittely jatkoa 24.11.2026
Viimeinen 8.12.2026
Heidi Suurkaulio ja Jere Laitinen TIES4600
Toimii kun data on samassa kansiossa skriptin kanssa
"""
import pandas as pd
import datetime as dt
import numpy as np
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split, KFold, cross_val_score
from sklearn.linear_model import LinearRegression, Lasso

#luetaan data
data = pd.read_csv("layoffs_events.csv")

#tarkastetaan muoto
print(data.columns)
print(data.shape)

#katsotaan stage-muuttujan arvot
unique = data["stage"].unique()
print(len(unique))
for u in unique:
    print(u)

#täytetään nan, voi halutessaan tarkastaa
data["stage"] = data["stage"].fillna("Unknown")
unique = data["stage"].unique()
print(len(unique)) #jos on 16, nan on hävinnyt

#korvataan rahoutstilanne 0, 1 koodauksella
dummies_stage = pd.get_dummies(data["stage"], dtype=int)
data = data.join(dummies_stage)
print(data.shape) #pitäisi lisätä sarakkeita 11 + 16

#muutetaan is ai company true ja false 0 ja 1
data["is_ai_company"] = data["is_ai_company"].astype(int)

#poistetaan stage, source url ja location kokonaan
data = data.drop(["stage", "source_url", "location"], axis=1)
print(data.shape) 
#tässä lähti 3 pitäisi olla 24

#poistetaan raised mm dollarinmerkit ja pilkut
data["raised_mm"] = data["raised_mm"].str.replace(r"\$|,", "", regex=True)
#muunnetaan raised mm numeeriseksi, liukuluvuksi (float)
data["raised_mm"] = pd.to_numeric(data["raised_mm"], downcast="float")

#poistetaan prosenttimerkit
data["pct_workforce"] = data["pct_workforce"].str.replace("%", "")
#muunnetaan numeeriseksi
data["pct_workforce"] = pd.to_numeric(data["pct_workforce"], downcast="float")
#jaetaan 100:lla
data["pct_workforce"] = data["pct_workforce"]/100

#muunnetaan maa country 0 1 arvoiksi sen perusteella onko se USA, USA on 1
def is_usa(country):
    if country == "United States":
        return 1
    return 0

data["country"] = data["country"].apply(lambda country: is_usa(country))
data = data.rename(columns={"country": "country_is_usa"})
# tarkastetaan, että arvoja on nyt vain 2
print(len(data["country_is_usa"].unique()))

#pitää miettiä mitä näille tekee?
print(len(data["industry"].unique()))

#muunnetaan päivämäärät numeroarvoiksi, jotka alkavat mystisestä päivästä 1.1.0001
dates = data["date"].apply(lambda d: dt.datetime.strptime(d, "%Y-%m-%d"))
data["date"] = dates.apply(lambda d: d.toordinal())

#TODO alustavaa, mietitään yhdessä miten alat yhdistetään?
data["industry"] = data["industry"].fillna("Other")
print((data["industry"].unique()))
data["industry"] = data["industry"].replace("Recruiting", "HR")
data["industry"] = data["industry"].replace(
    ["Logistics", "Transportat…", "Energy", "Construction", "Aerospace"], "Infrastructu…")
data["industry"] = data["industry"].replace("Marketing", "Media")
data["industry"] = data["industry"].replace("Retail", "Sales")
data["industry"] = data["industry"].replace("Retail", "Sales")
print((data["industry"].unique()))

dummies_industry = pd.get_dummies(data["industry"], dtype=int)
data = data.join(dummies_industry)
data = data.drop("industry", axis=1)

data = data.set_index("company")

#tarkastetaan tyhjien irtisanomismäärien määrät
print(data["layoff_count"].isna().sum())

korrelaatiomatriisi = data.corr()

#kerätään rivit, joista irtisanomismäärät puuttuvat omaan taulukkoon ja 
#poistetaan ne datasta
puuttuvat_lukumaarat = data.loc[data["layoff_count"].isna()]
puuttuvat_lukumaarat = puuttuvat_lukumaarat.drop("layoff_count", axis=1)
data = data.loc[data["layoff_count"].notna()]
data["layoff_count"] = np.log(data["layoff_count"])

"""
Sovitetaan malli
Poistetaan ensin kaikki tyhjät arvot
"""
data = data.dropna(axis=0)

#valitaan x muuttujat ja selittettävä muuttuja (y) irtisanottujen määrä
X_variables = data.drop("layoff_count", axis=1)
y_variable = data["layoff_count"]

#muodostetaan koulutus ja testiaineisto
X_train, X_test, y_train, y_test = train_test_split(X_variables, y_variable, test_size=0.3)

#muodostetaan skaalaaja
scaler = MinMaxScaler()
scaler.set_output(transform='pandas')

#ristiinvalidoidaan ja etsitään paras sakkotermi lassoregressiolle
alphas = np.logspace(-4, 4, 60)
lasso_scores = {}
for a in alphas:
    lasso = Lasso(alpha=a)
    pipeline = make_pipeline(scaler, lasso)
    cv = KFold(n_splits=5)
    alpha_mean = np.mean(cross_val_score(pipeline, X_train, y_train, cv = cv, scoring="neg_mean_squared_error"))
    lasso_scores[str(a)] = alpha_mean

#otetaan paras alpha arvo ylös
best_alpha = max(lasso_scores, key=lasso_scores.get)

#skaalataan uudelleen testiaineisto
X_train_scaled = scaler.fit_transform(X_train)

#koulutetaan tavallinen regressiomalli
reg = LinearRegression()
reg.fit(X_train_scaled, y_train)
reg_score = reg.score(X_train_scaled, y_train)

print(f"Selitysaste regressiolle {reg_score}")

#koulutetaan lasso regressio parhaalla alpha arvolla
print(f"Paras alfa-arvo, jolla koulutamme lasson {best_alpha}")
lasso = Lasso(float(best_alpha))
lasso.fit(X_train_scaled, y_train)
lasso_score = lasso.score(X_train_scaled, y_train)
print(f"Selitysaste lasso regressiolle {lasso_score}")

"""
Testataan mallit testiaineistolla
Käytetään ensin skaalaajaa
"""
X_test = scaler.transform(X_test)
regression_predicted = reg.predict(X_test)
lasso_predicted = lasso.predict(X_test)

print("Testivirhe lineaarisella regressiolla : " + str(np.sum(np.square(regression_predicted - y_test))))
print("Testivirhe lassoregressiolla : " + str(np.sum(np.square(lasso_predicted - y_test))))

"""
Yritetään vielä ennustaa puuttuvia muuttujia "uudella datalla"
"""
puuttuvat_lukumaarat = puuttuvat_lukumaarat.dropna()
scaled_puuttuvat_lukumaarat = scaler.transform(puuttuvat_lukumaarat)

reg_predicted_puuttuvat = reg.predict(scaled_puuttuvat_lukumaarat)
lasso_predicted_puuttuvat = lasso.predict(scaled_puuttuvat_lukumaarat)

puuttuvat_lukumaarat["reg_predicted_layoff_count"] = np.floor(np.exp(reg_predicted_puuttuvat))
puuttuvat_lukumaarat["lasso_predicted_layoff_counts"] = np.floor(np.exp(lasso_predicted_puuttuvat))
