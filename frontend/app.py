import streamlit as st
import requests

API_URL = "http://localhost:8000/query"

st.set_page_config(page_title="Dotmite QA", layout="centered")
st.title("Dotmite Website Q&A")
st.write("Ask questions about Dotmite content!")

if "user_query" not in st.session_state:
    st.session_state.user_query = ""
if "last_response" not in st.session_state:
    st.session_state.last_response = {}

def fetch_answer(query):
    try:
        response = requests.post(API_URL, json={"query": query, "top_k": 5})
        if response.status_code == 200:
            st.session_state.last_response = response.json()
        else:
            st.error(f"Error from backend: {response.text}")
    except Exception as e:
        st.error(f"Failed to query backend: {str(e)}")

user_input = st.text_input(
    "Enter your question:",
    value=st.session_state.user_query,
    key="input_query" 
)

if st.button("Ask"):
    st.session_state.user_query = user_input
    fetch_answer(user_input)

if st.session_state.last_response:
    data = st.session_state.last_response

    st.markdown("### Answer:")
    st.write(data.get("answer", "No answer returned."))

    recs = data.get("recommendations", [])
    if recs:
        st.markdown("### Recommended Questions:")
       
        row_size = 3
        for i in range(0, len(recs), row_size):
            cols = st.columns(row_size)
            for j, rec in enumerate(recs[i:i+row_size]):
                if cols[j].button(rec):
                    st.session_state.user_query = rec
                    fetch_answer(rec)
                    st.rerun() 
