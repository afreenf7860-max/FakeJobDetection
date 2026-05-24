import joblib
import shap
import pandas as pd


model=joblib.load(
    "models/fake_job_model.pkl"
)


def get_shap_explanation(text):

    tfidf=model.named_steps[
        "tfidf"
    ]

    classifier=model.named_steps[
        "model"
    ]

    transformed=tfidf.transform(
        [text]
    )

    explainer=shap.Explainer(
        classifier,
        transformed
    )

    shap_values=explainer(
        transformed
    )

    feature_names=tfidf.get_feature_names_out()

    values=shap_values.values[0]

    df=pd.DataFrame({

        "word":feature_names,
        "impact":values

    })

    df=df.sort_values(
        by="impact",
        ascending=False
    )

    top_words=df.head(
        5
    )

    return top_words