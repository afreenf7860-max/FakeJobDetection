import streamlit as st
import joblib
import plotly.express as px
import plotly.graph_objects as go
import pandas as pd
from streamlit_option_menu import option_menu
import sys
import os

sys.path.append(
    os.path.abspath(
        os.path.join(
            os.path.dirname(__file__),
            ".."
        )
    )
)

from src.shap_explain import get_shap_explanation


st.set_page_config(
    page_title="AI Fake Job Detector",
    page_icon="🛡️",
    layout="wide"
)


# ---------- STYLE ----------

st.markdown("""

<style>

.stApp{

background:
linear-gradient(
135deg,
#050816,
#111827,
#1e293b
);

color:white;
}

.main-title{

font-size:60px;
font-weight:900;

background:
linear-gradient(
90deg,
#00DBDE,
#FC00FF
);

-webkit-background-clip:text;

-webkit-text-fill-color:transparent;
}

.subtitle{

font-size:18px;
color:#d1d5db;
}

.metric-box{

padding:20px;
border-radius:25px;

background:rgba(
255,
255,
255,
0.05
);

border:1px solid rgba(
255,
255,
255,
0.1
);

backdrop-filter:blur(20px);

text-align:center;

}

</style>

""",unsafe_allow_html=True)



model=joblib.load(
"models/fake_job_model.pkl"
)


selected=option_menu(

menu_title=None,

options=[
"Dashboard"
],

icons=[
"shield-check"
],

orientation="horizontal"

)



st.markdown(

"""

<div class='main-title'>

🛡 AI Fake Job Detection

</div>

""",

unsafe_allow_html=True

)


st.markdown(

"""

<div class='subtitle'>

Analyze job descriptions with Machine Learning and detect suspicious opportunities

</div>

""",

unsafe_allow_html=True

)

st.write("")
st.write("")



text=st.text_area(

"Paste Job Description",

height=250,

placeholder="Paste complete job description..."

)



if st.button(
"Analyze Job"
):


    prediction=model.predict(
        [text]
    )


    probability=model.predict_proba(
        [text]
    )



    score=round(
    probability[0][1]*100,
    2
    )


    confidence=max(
    score,
    100-score
    )


    c1,c2,c3=st.columns(
    3
    )


    with c1:

        st.metric(
        "Prediction",
        "Fake 🚨" if prediction[0]==1 else "Real ✅"
        )


    with c2:

        st.metric(
        "Risk",
        f"{score}%"
        )


    with c3:

        st.metric(
        "Confidence",
        f"{confidence}%"
        )



    left,right=st.columns(
    2
    )


    with left:


        gauge=go.Figure(

        go.Indicator(

        mode="gauge+number",

        value=score,

        title={
        "text":"Fraud Risk"
        },

        gauge={

        "axis":{
        "range":[0,100]
        }

        }

        )

        )

        st.plotly_chart(
        gauge,
        use_container_width=True
        )




    with right:


        chart=pd.DataFrame({

        "Type":[
        "Real",
        "Fake"
        ],

        "Score":[
        100-score,
        score
        ]

        })


        fig=px.pie(

        chart,

        values="Score",

        names="Type",

        hole=.75

        )


        st.plotly_chart(
        fig,
        use_container_width=True
        )



    st.subheader(
    "AI Explanation"
    )



    explanation=(
    get_shap_explanation(
    text
    )
    )


    st.dataframe(
    explanation,
    use_container_width=True
    )