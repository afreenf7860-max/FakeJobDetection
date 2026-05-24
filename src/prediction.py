import joblib


model=joblib.load(
"models/fake_job_model.pkl"
)


sample_job="""

Urgent hiring

No experience required

Earn ₹100000 per week

Registration fee required

"""


prediction=model.predict(
[sample_job]
)

probability=model.predict_proba(
[sample_job]
)


if prediction[0]==1:

    print(
    "Fake Job"
    )

else:

    print(
    "Real Job"
    )


print(
"Risk score:",
round(
probability[0][1]*100,
2
),
"%"
)