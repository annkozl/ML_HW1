import pickle
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st
from sklearn.metrics import r2_score

BASE = Path(__file__).parent  # пути считаем от папки с app.py, чтобы запуск работал из любой папки

st.set_page_config(page_title="Цены на автомобили", layout="wide")

NUM_RAW = ["mileage", "engine", "max_power"]  # в сырых данных это строки с единицами измерения
FEATURES = ["year", "km_driven", "fuel", "seller_type", "transmission",
            "owner", "mileage", "engine", "max_power", "seats"]


# ---------- загрузка модели и данных ----------
@st.cache_resource
def load_model():
    with open(BASE / "model.pickle", "rb") as f:
        return pickle.load(f)


def to_number(s):
    """'23.4 kmpl' -> 23.4, '1248 CC' -> 1248.0; числа остаются числами."""
    return pd.to_numeric(s.astype(str).str.extract(r"([\d.]+)")[0], errors="coerce")


@st.cache_data
def load_train():
    df = pd.read_csv(BASE / "data" / "cars_train.csv")
    feats = [c for c in df.columns if c != "selling_price"]
    df = df.drop_duplicates(subset=feats).reset_index(drop=True)
    for c in NUM_RAW:
        df[c] = to_number(df[c])
    return df.drop(columns="torque")


def predict_price(df, art):
    """Те же шаги, что в ноутбуке: медианы -> OHE -> скейлер -> модель -> exp."""
    df = df.copy()
    for c in NUM_RAW:
        df[c] = to_number(df[c])
    cols = list(art["medians"])
    df[cols] = df[cols].fillna(art["medians"])
    enc = pd.DataFrame(art["ohe"].transform(df[art["ohe_cols"]]),
                       columns=art["ohe"].get_feature_names_out(art["ohe_cols"]), index=df.index)
    X = pd.concat([df[art["num_cols"]], enc], axis=1)[art["feature_names"]]
    X_s = pd.DataFrame(art["scaler"].transform(X), columns=art["feature_names"])
    pred = art["model"].predict(X_s)
    return np.exp(pred) if art["log_target"] else pred


art = load_model()
train = load_train()

st.title("Предсказание стоимости автомобиля")
tab_eda, tab_pred, tab_w = st.tabs(["EDA", "Предсказание цены", "Веса модели"])

# ---------- 1. EDA ----------
with tab_eda:
    st.subheader("Данные")
    st.write(f"Train после удаления дублей: {train.shape[0]} строк, {train.shape[1]} столбцов")
    st.dataframe(train.head(20))

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Распределение цены**")
        fig, ax = plt.subplots()
        sns.histplot(train["selling_price"], bins=40, ax=ax)
        st.pyplot(fig)
    with c2:
        st.markdown("**Распределение логарифма цены**")
        fig, ax = plt.subplots()
        sns.histplot(np.log(train["selling_price"]), bins=40, ax=ax)
        st.pyplot(fig)
    st.caption("Цена скошена вправо, а ее логарифм распределен ближе к нормальному, "
               "поэтому лучшая модель обучена на логарифме цены.")

    c3, c4 = st.columns(2)
    with c3:
        st.markdown("**Корреляции числовых признаков**")
        fig, ax = plt.subplots()
        sns.heatmap(train.select_dtypes("number").corr(), annot=True, fmt=".2f",
                    cmap="coolwarm", vmin=-1, vmax=1, ax=ax)
        st.pyplot(fig)
    with c4:
        st.markdown("**Цена и числовой признак**")
        x_col = st.selectbox("Признак", ["max_power", "year", "engine", "km_driven", "mileage"])
        fig, ax = plt.subplots()
        sns.scatterplot(data=train, x=x_col, y="selling_price", alpha=0.3, s=12, ax=ax)
        ax.set_yscale("log")
        st.pyplot(fig)

    st.markdown("**Цена по категориальному признаку**")
    cat = st.selectbox("Категория", ["fuel", "seller_type", "transmission", "owner"])
    fig, ax = plt.subplots(figsize=(8, 3.5))
    sns.boxplot(data=train, x=cat, y="selling_price", ax=ax)
    ax.set_yscale("log")
    st.pyplot(fig)

# ---------- 2. Предсказание ----------
with tab_pred:
    mode = st.radio("Как ввести данные", ["Ввести признаки вручную", "Загрузить CSV"], horizontal=True)

    if mode == "Ввести признаки вручную":
        with st.form("manual"):
            a, b, c = st.columns(3)
            year = a.number_input("Год выпуска", 1980, 2025, 2015)
            km = b.number_input("Пробег, км", 0, 3_000_000, 70_000, step=1000)
            seats = c.selectbox("Число мест", [2, 4, 5, 6, 7, 8, 9, 10, 14], index=2)
            fuel = a.selectbox("Топливо", sorted(train["fuel"].unique()))
            seller = b.selectbox("Продавец", sorted(train["seller_type"].unique()))
            trans = c.selectbox("Коробка передач", sorted(train["transmission"].unique()))
            owner = a.selectbox("Владелец", sorted(train["owner"].unique()))
            mileage = b.number_input("Расход, kmpl", 0.0, 50.0, float(art["medians"]["mileage"]))
            engine = c.number_input("Объем двигателя, CC", 500, 5000, int(art["medians"]["engine"]))
            power = a.number_input("Мощность, bhp", 30.0, 500.0, float(art["medians"]["max_power"]))
            ok = st.form_submit_button("Предсказать цену")
        if ok:
            row = pd.DataFrame([{"year": year, "km_driven": km, "fuel": fuel, "seller_type": seller,
                                 "transmission": trans, "owner": owner, "mileage": mileage,
                                 "engine": engine, "max_power": power, "seats": seats}])
            price = predict_price(row, art)[0]
            st.success(f"Предсказанная цена: {price:,.0f} руб.".replace(",", " "))
    else:
        st.write("CSV должен содержать столбцы: " + ", ".join(FEATURES) +
                 ". Столбцы mileage, engine, max_power можно с единицами измерения (как в исходных данных). "
                 "Если есть столбец selling_price, покажем качество.")
        file = st.file_uploader("CSV-файл", type="csv")
        if file is not None:
            data = pd.read_csv(file)
            missing = [c for c in FEATURES if c not in data.columns]
            if missing:
                st.error("Не хватает столбцов: " + ", ".join(missing))
            else:
                try:
                    data["predicted_price"] = predict_price(data, art).round(0)
                    st.dataframe(data)
                    if "selling_price" in data.columns:
                        st.write(f"R2 на загруженных данных: "
                                 f"{r2_score(data['selling_price'], data['predicted_price']):.3f}")
                    st.download_button("Скачать результат", data.to_csv(index=False).encode("utf-8"),
                                       "predictions.csv", "text/csv")
                except Exception as e:
                    st.error(f"Не удалось сделать предсказание: {e}")

# ---------- 3. Веса модели ----------
with tab_w:
    st.subheader("Коэффициенты Ridge (признаки стандартизованы)")
    w = pd.Series(art["model"].coef_, index=art["feature_names"]).sort_values()
    fig, ax = plt.subplots(figsize=(8, 7))
    colors = ["tab:red" if v < 0 else "tab:blue" for v in w]
    ax.barh(w.index, w.values, color=colors)
    ax.axvline(0, color="black", lw=0.8)
    ax.set_xlabel("вес (изменение log(цены) при росте признака на 1 std)")
    st.pyplot(fig)
    st.caption("Модель обучена на логарифме цены, поэтому вес показывает, как меняется log(цены). "
               "Положительный вес повышает цену, отрицательный понижает. "
               "Самые важные признаки: max_power и year.")
