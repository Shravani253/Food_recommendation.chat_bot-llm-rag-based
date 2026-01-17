import streamlit as st

from shared_function import (
    load_food_data,
    create_similarity_search_collection,
    populate_similarity_collection,
    perform_similarity_search
)

from interactive_search import (
    generate_llm_rag_response,
)

# -------------------------------------------------
# PAGE CONFIG
# -------------------------------------------------
st.set_page_config(
    page_title="🍽️ Food Recommendation Chatbot",
    layout="wide"
)

# -------------------------------------------------
# INIT RAG SYSTEM (RUN ONCE)
# -------------------------------------------------
@st.cache_resource
def init_rag():
    food_items = load_food_data("./FoodDataSet.json")

    collection = create_similarity_search_collection(
        "enhanced_rag_food_chatbot",
        {"description": "Food RAG chatbot"}
    )

    populate_similarity_collection(collection, food_items)
    return collection

collection = init_rag()

# -------------------------------------------------
# SESSION STATE
# -------------------------------------------------
if "messages" not in st.session_state:
    st.session_state.messages = []

if "mode" not in st.session_state:
    st.session_state.mode = "chat"  # chat | compare

# -------------------------------------------------
# HEADER
# -------------------------------------------------
st.title("🤖 Food Recommendation Chatbot")
st.caption("Type things like: *I want to eat Italian*")

st.markdown(
    """
**Commands**
- `help` → show instructions  
- `quit` → clear chat  
"""
)

# -------------------------------------------------
# SHOW CHAT HISTORY
# -------------------------------------------------
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# -------------------------------------------------
# CHAT INPUT
# -------------------------------------------------
user_input = st.chat_input("What are you craving today?")

if user_input:
    user_input = user_input.strip()

    # Store user message
    st.session_state.messages.append(
        {"role": "user", "content": user_input}
    )

    # -------------------------------------------------
    # COMMAND HANDLING
    # -------------------------------------------------
    if user_input.lower() == "help":
        response = (
            "🍕 **How to use this chatbot**\n\n"
            "- Ask for food recommendations\n"
            "  *Example:* `I want to eat Italian`\n\n"
            "- Type `compare` to compare food options\n"
            "- Type `quit` to reset the chat"
        )

    elif user_input.lower() == "quit":
        st.session_state.messages = []
        st.session_state.mode = "chat"
        st.experimental_rerun()

    elif user_input.lower() == "compare":
        st.session_state.mode = "compare"
        response = "🔍 Compare mode enabled. Tell me what you want to compare."

    # -------------------------------------------------
    # COMPARE MODE
    # -------------------------------------------------
    elif st.session_state.mode == "compare":
        results = perform_similarity_search(collection, user_input, 5)
        response = generate_llm_comparison(user_input, results)
        st.session_state.mode = "chat"

    # -------------------------------------------------
    # NORMAL CHAT MODE
    # -------------------------------------------------
    else:
        results = perform_similarity_search(collection, user_input, 5)
        response = generate_llm_rag_response(user_input, results)

    # Store bot response
    st.session_state.messages.append(
        {"role": "assistant", "content": response}
    )

    # Display bot response
    with st.chat_message("assistant"):
        st.markdown(response)
