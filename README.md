# 🍽️ Food Recommendation Chatbot  
### LLM + RAG based Intelligent Food Suggestion System

This project is an AI-powered food recommendation chatbot built using **Retrieval-Augmented Generation (RAG)** and **Google Gemini LLM**.  
It combines semantic search over a food dataset with natural language generation to give smart, friendly, and context-aware food suggestions.

Instead of hard-coding rules, the chatbot *understands* food data using embeddings and uses an LLM to respond like a human assistant.

---

## 🧠 How the System Works (LLM + RAG)

This project follows a **RAG (Retrieval-Augmented Generation)** architecture:

1. 📦 **Food Dataset**  
   The `FoodDataSet.json` file contains food items with:
   - Food name  
   - Cuisine type  
   - Calories  
   - Other attributes  

2. 🧬 **Embedding Creation**  
   Each food item is converted into a numerical vector (embedding) that captures its meaning.

3. 🗄️ **ChromaDB (Vector Database)**  
   - These embeddings are stored in **ChromaDB**  
   - It allows fast similarity search  
   - When a user asks something like:  
     > "Suggest me a low calorie Indian snack"  
     the query is also embedded and compared against stored food embeddings.

4. 🔍 **Retrieval**  
   The most relevant food items are retrieved from ChromaDB.

5. 🤖 **LLM (Google Gemini)**  
   The retrieved food data is sent as context to the Gemini model:
   - Model used:  
     ```
     models/gemini-flash-latest
     ```
   - Gemini generates a short, friendly, natural language recommendation.

So the pipeline is:

