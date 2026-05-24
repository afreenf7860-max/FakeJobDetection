import pandas as pd
import re


def clean_text(text):

    text=str(text)

    text=text.lower()

    text=re.sub(r'[^a-zA-Z ]',' ',text)

    text=' '.join(text.split())

    return text


df=pd.read_csv(
    "data/raw/fake_job_postings.csv"
)

df=df.fillna("")

df["combined_text"]=(
    df["title"]+" "+
    df["description"]+" "+
    df["requirements"]
)

df["combined_text"]=(
    df["combined_text"]
    .apply(clean_text)
)

df.to_csv(
    "data/processed/cleaned_jobs.csv",
    index=False
)

print(
    "Preprocessing completed"
)