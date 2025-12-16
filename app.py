import streamlit as st
import pandas as pd
import joblib

scaler = joblib.load("scaler.pkl")
kmeans = joblib.load("kmeans_model.pkl")
logreg = joblib.load("logreg_model.pkl")
feature_columns = joblib.load("feature_columns.pkl")

def prepare_user_input(user_df):
    user_encoded = pd.get_dummies(user_df)
    user_encoded = user_encoded.reindex(
        columns=feature_columns,
        fill_value=0
    )
    return user_encoded

st.title("Clustering Risiko Bullying Siswa")

with st.form("form_bullying"):
    age = st.selectbox(
        "Usia",
        [
            "13 years or younger",
            "14 years",
            "15 years",
            "16 years",
            "17 years or older"
        ]
    )

    sex = st.selectbox("Jenis Kelamin", ["male", "female"])

    bullied_school = st.selectbox("Dibully di sekolah", ["yes", "no"])
    bullied_outside = st.selectbox("Dibully di luar sekolah", ["yes", "no"])
    cyber = st.selectbox("Cyber bullying", ["yes", "no"])

    attacked = st.selectbox("Diserang fisik", ["yes", "no"])
    fighting = st.selectbox("Perkelahian", ["yes", "no"])

    lonely = st.selectbox("Merasa kesepian", ["yes", "no"])
    lonely_often = st.selectbox("Sering merasa kesepian", ["yes", "no"])

    friends = st.selectbox("Jumlah teman dekat", ["0", "1", "2", "3 or more"])

    miss_school = st.selectbox("Bolos tanpa izin", ["yes", "no"])
    miss_class = st.selectbox("Sering melewatkan kelas", ["yes", "no"])

    kind_students = st.selectbox("Siswa lain baik & membantu", ["yes", "no"])
    parents = st.selectbox("Orang tua memahami masalah", ["yes", "no"])

    underweight = st.selectbox("Berat badan kurang", ["yes", "no"])
    overweight = st.selectbox("Berat badan berlebih", ["yes", "no"])
    obese = st.selectbox("Obesitas", ["yes", "no"])

    submit = st.form_submit_button("Lihat Hasil")

if submit:
    user_input = {
        "Bullied_on_school_property_in_past_12_months": bullied_school,
        "Bullied_not_on_school_property_in_past_12_months": bullied_outside,
        "Cyber_bullied_in_past_12_months": cyber,
        "Custom_Age": age,
        "Sex": sex,
        "Physically_attacked": attacked,
        "Physical_fighting": fighting,
        "Felt_lonely": lonely,
        "Close_friends": friends,
        "Miss_school_no_permission": miss_school,
        "Other_students_kind_and_helpful": kind_students,
        "Parents_understand_problems": parents,
        "Most_of_the_time_or_always_felt_lonely": lonely_often,
        "Missed_classes_or_school_without_permission": miss_class,
        "Were_underweight": underweight,
        "Were_overweight": overweight,
        "Were_obese": obese
    }

    user_df = pd.DataFrame([user_input])

    for col in user_df.columns:
        user_df[col] = user_df[col].astype(str).str.lower().str.strip()

    user_encoded = prepare_user_input(user_df)

    user_scaled = scaler.transform(user_encoded)

    cluster = kmeans.predict(user_scaled)[0]
    cluster_lr = logreg.predict(user_encoded)[0]

    cluster_desc = {
        0: "Risiko bullying rendah",
        1: "Risiko bullying sedang",
        2: "Risiko bullying tinggi"
    }

    st.subheader("Hasil")
    st.write(f"Cluster (KMeans): {cluster}")
    st.write(f"Cluster (Logistic Regression): {cluster_lr}")
    st.success(cluster_desc[cluster])
