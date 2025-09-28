# 🤖 Agentic HR Chatbot

An **agentic, planner-based HR chatbot** that uses **Google Gemini GenAI**, **FAISS**, and **AbstractAPI** to answer HR questions intelligently. It can:

- Retrieve answers from **internal HR policy documents** (`hr_policies.pdf`)
- Check **public holidays** for different countries
- Provide **direct answers** using LLM when no tool is needed

---

## 🗂 Project Structure

agentic-hr-chatbot/
├── hr_policies.pdf # PDF containing HR policies
├── faiss_index.bin # FAISS vector index (auto-generated)
├── faiss_meta.json # Metadata for FAISS index
├── agentic_hr_chatbot.py # Console-based agentic HR chatbot
├── streamlit_app.py # Streamlit web app interface
├── streamlit_debug.py # Debug environment and files
├── tools.py # LangChain tools (Knowledge Base + Holiday API)
├── requirement.txt # Python dependencies
├── test_gemini_model.py # Test script for Gemini API
└── .env # Environment variables (GEMINI_API_KEY, ABSTRACT_API_KEY)

markdown
Copy code

---

## ⚡ Features

1. **Policy Retrieval (RAG)**  
   - Uses FAISS vector search on `hr_policies.pdf`.
   - Provides answers with **page citations**.
   - Falls back to **local embeddings** if Gemini embeddings fail.

2. **Holiday Checker**  
   - Checks if a specific date is a public holiday using **AbstractAPI**.
   - Supports countries: `IN`, `US`, `GB`.

3. **Direct Answers**  
   - Uses **Gemini LLM** to answer general HR queries not covered by policies or holidays.

4. **Planner-based Tool Selection**  
   - Automatically chooses between `POLICY`, `HOLIDAY`, or `DIRECT` based on the user question.

---

## 🛠 Requirements

- Python 3.10+
- Install dependencies:

```bash
pip install -r requirement.txt
Environment variables in .env:


GEMINI_API_KEY=your_gemini_api_key_here
ABSTRACT_API_KEY=your_abstract_api_key_here
🚀 Running the Chatbot
1. Console-based chatbot
bash
Copy code
python agentic_hr_chatbot.py
Type your HR question, or exit to quit.

2. Streamlit Web App
bash
Copy code
streamlit run streamlit_app.py
Ask HR questions via a chat interface

The app will:
Decide which tool to use
Fetch relevant policies or holiday info
Display the answer in the chat

3. Debug Environment (Streamlit)
bash
Copy code
streamlit run streamlit_debug.py
Shows:

Python version
Current working directory
Environment variable status
Files in project root

⚙️ How It Works
Policy Tool
Loads or builds FAISS index from hr_policies.pdf.
Queries are embedded using Gemini embeddings or local sentence-transformers.
Retrieves top-k relevant excerpts and synthesizes the answer with page citations.

Holiday Tool
Parses user query for a date and country.
Calls AbstractAPI to check if the date is a public holiday.

Planner
Uses Gemini LLM to select the appropriate tool:
POLICY → internal policy KB
HOLIDAY → holiday checker
DIRECT → general LLM answer

⚠️ Notes
FAISS index is auto-generated if missing, using hr_policies.pdf.
Make sure hr_policies.pdf is in the project root.
Holiday API requires AbstractAPI key.
Gemini API key is required for LLM and embeddings.

🧰 Testing Gemini API
bash
Copy code
python test_gemini_model.py
🔗 References
Google GenAI (Gemini) Python SDK

FAISS for vector search
AbstractAPI Holidays
Sentence Transformers

👨‍💻 Author
Suraj Kumar Rawani
Data Science / Machine Learning Intern