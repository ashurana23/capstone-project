import json

import streamlit as st

from guards import guard
from mock_llm import FALLBACK, REFUSAL
from rag import Store, answer, load


@st.cache_resource           
def get_store():
    with open("outputs/rag_choice.json") as f:
        choice = json.load(f)
    articles, _ = load()
    return Store(articles, choice["strategy"]), choice


st.title("Airtel Care Desk Assistant")
store, choice = get_store()

if "history" not in st.session_state:
    st.session_state.history = []

question = st.text_input("Ask the care desk", key="question")
if st.button("Ask", key="ask"):
    decision = guard(question)
    if decision != "allow":                                  
        outcome = f"Blocked: {decision}"
        st.warning(outcome)
    else:
        outcome = answer(store, question, choice["k"], choice["threshold"])
        if outcome in (FALLBACK, REFUSAL):
            st.error(outcome)
        else:
            st.success(outcome)
    st.session_state.history.append({"question": question, "outcome": outcome})

st.sidebar.markdown("### History")
for item in st.session_state.history:
    st.sidebar.markdown(f"**Q:** {item['question']}  \n**A:** {item['outcome']}")
    st.sidebar.divider()