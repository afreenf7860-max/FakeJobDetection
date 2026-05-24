import pandas as pd
import joblib

from sklearn.model_selection import train_test_split

from sklearn.feature_extraction.text import TfidfVectorizer

from sklearn.linear_model import LogisticRegression

from sklearn.pipeline import Pipeline

from sklearn.metrics import classification_report


df=pd.read_csv(
    "data/processed/cleaned_jobs.csv"
)


X=df["combined_text"]

y=df["fraudulent"]


X_train,X_test,y_train,y_test=\
train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)


pipeline=Pipeline([

("tfidf",
TfidfVectorizer(
max_features=5000
)),

("model",
LogisticRegression(
max_iter=1000
))

])


pipeline.fit(
X_train,
y_train
)


prediction=pipeline.predict(
X_test
)


print(
classification_report(
y_test,
prediction
)
)


joblib.dump(
pipeline,
"models/fake_job_model.pkl"
)

print(
"Model saved"
)