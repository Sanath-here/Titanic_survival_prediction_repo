import streamlit as st
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer

# =====================
# LOAD & TRAIN MODEL
# =====================
@st.cache_data
def load_model():
    df = pd.read_csv("train.csv")

    # Drop irrelevant columns
    df = df.drop(["PassengerId", "Name", "Ticket", "Cabin"], axis=1)

    # Define feature types
    numeric_features = ["Age", "SibSp", "Parch", "Fare", "Pclass"]
    categorical_features = ["Sex", "Embarked"]

    X = df.drop("Survived", axis=1)
    y = df["Survived"]

    # Preprocessing pipeline
    numeric_transformer = SimpleImputer(strategy="median")
    categorical_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_features),
            ("cat", categorical_transformer, categorical_features)
        ]
    )

    model = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("classifier", LogisticRegression(max_iter=1000))
    ])

    # Split & train
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model.fit(X_train, y_train)

    return model

model = load_model()

# =====================
# UI DESIGN
# =====================
st.title("🚢 Titanic Survival Predictor")
st.write("Enter passenger details below:")

pclass = st.selectbox("Passenger Class", [1, 2, 3])
sex = st.selectbox("Sex", ["male", "female"])
age = st.slider("Age", 0, 80, 25)
sibsp = st.number_input("Siblings/Spouse onboard", 0, 10, 0)
parch = st.number_input("Parents/Children onboard", 0, 10, 0)
fare = st.number_input("Fare", 0.0, 500.0, 50.0)
embarked = st.selectbox("Embarked", ["C", "Q", "S"])

# =====================
# PREDICTION
# =====================
if st.button("Predict"):
    input_df = pd.DataFrame([{
        "Pclass": pclass,
        "Sex": sex,
        "Age": age,
        "SibSp": sibsp,
        "Parch": parch,
        "Fare": fare,
        "Embarked": embarked
    }])

    result = model.predict(input_df)[0]

    if result == 1:
        st.success("✅ This passenger is likely to SURVIVE")
    else:
        st.error("❌ This passenger is NOT likely to survive")