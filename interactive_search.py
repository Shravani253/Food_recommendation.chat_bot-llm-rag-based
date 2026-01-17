from shared_function import *
from typing import List, Dict
from google import genai
from dotenv import load_dotenv
import os

# -------------------- ENV & CLIENT --------------------
load_dotenv()

client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

model="models/gemini-flash-latest"

# -------------------- GLOBALS --------------------
food_items = []


# -------------------- LLM HELPERS --------------------
def call_llm(prompt: str) -> str:
    response = client.models.generate_content(
        model=model,
        contents=prompt,
        config={
            "temperature": 0.7,
            "max_output_tokens": 1024
        }
    )
    return response.text.strip() if response and response.text else ""


def prepare_context_for_llm(query: str, search_results: List[Dict]) -> str:
    if not search_results:
        return "No relevant food items found."

    context = ["Relevant food options:"]
    for i, r in enumerate(search_results[:3], 1):
        context.append(
            f"{i}. {r['food_name']} | {r['cuisine_type']} | "
            f"{r['food_calories_per_serving']} calories"
        )
    return "\n".join(context)


def generate_llm_rag_response(query: str, search_results: List[Dict]) -> str:
    context = prepare_context_for_llm(query, search_results)

    prompt = f"""
You are a food recommendation assistant.

User query: {query}

{context}

Give a short, friendly recommendation.
"""

    text = call_llm(prompt)
    return text if text else generate_fallback_response(query, search_results)


def generate_fallback_response(query: str, search_results: List[Dict]) -> str:
    if not search_results:
        return "Sorry, I couldn't find matching food items."

    top = search_results[0]
    return (
        f"You might like {top['food_name']}, a {top['cuisine_type']} dish "
        f"with {top['food_calories_per_serving']} calories."
    )


# -------------------- CLI CHATBOT --------------------
def enhanced_rag_food_chatbot(collection):
    print("\n🤖 Enhanced RAG Food Recommendation Chatbot")
    print("Type 'quit' to exit")

    while True:
        query = input("\n👤 You: ").strip()

        if not query:
            continue
        if query.lower() in {"quit", "exit"}:
            print("👋 Goodbye!")
            break

        results = perform_similarity_search(collection, query)
        response = generate_llm_rag_response(query, results)
        print(f"\n🤖 Bot: {response}")


# -------------------- MAIN --------------------
def main():
    try:
        print("🔧 Initializing system...")

        global food_items
        food_items = load_food_data("./FoodDataSet.json")
        print(f"✅ Loaded {len(food_items)} food items")

        collection = create_similarity_search_collection(
            "enhanced_rag_food_chatbot",
            {"description": "Food RAG chatbot"}
        )
        populate_similarity_collection(collection, food_items)
        print("✅ Vector database ready")

        print("🔗 Testing LLM...")
        test = call_llm("Say hello in one word")
        if not test:
            raise RuntimeError("LLM test failed")
        print("✅ LLM connected")

        enhanced_rag_food_chatbot(collection)

    except Exception as e:
        print(f"❌ Error: {e}")


if __name__ == "__main__":
    main()
