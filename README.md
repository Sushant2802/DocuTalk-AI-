# DocuTalk_AI 🤖

A full-stack AI Chrome Extension that turns any webpage, YouTube video, or PDF into a conversational chatbot — powered by Google Gemini and LangChain.  
This is a personal portfolio project by **Sushant Mane** & **Ankush Parulekar**.

---

## 🚀 Features

- **Chat with Webpages:** Scrapes and processes any static webpage to answer your questions.  
- **Chat with YouTube:** Fetches multilingual video transcripts and automatically translates them to English.  
- **Chat with PDFs:** Reads any public PDF file from a URL and lets you chat with it in real-time.  
- **AI Chat Memory:** Remembers your conversation history for follow-up questions.  
- **One-Click Prompts:** Buttons for common tasks like "Summarize" and "List Key Topics."  
- **Markdown Rendering:** Displays the AI's formatted answers (bullet points, bold) correctly.  
- **Copy to Clipboard:** Easily copy any AI response.  
- **Error Handling:** Handles missing transcripts, invalid PDFs, or scanning errors gracefully.  

---

## 🛠️ Tech Stack

This project is a **monorepo** with two main parts:

### **Frontend (Chrome Extension):**
- HTML5  
- CSS3  
- JavaScript (ES6+)  
- `marked.js` (for Markdown rendering)  
- Chrome Extension Manifest V3 API  

### **Backend (Python API Server):**
- **Framework:** Flask (with Flask-CORS)  
- **AI / LangChain:**  
  - `langchain-google-genai` (for Gemini)  
  - `langchain-community` (for embeddings & vector stores)  
  - `langchain-text-splitters` (for text chunking)  
  - `langchain-core` (for message & runnable management)  
- **LLM:** Google Gemini (`gemini-2.5-flash-lite`)  
- **Embeddings:** HuggingFace (`sentence-transformers/all-MiniLM-L6-v2`)  
- **Vector Store:** `faiss-cpu` (for in-memory semantic search)  
- **Data Loaders:**  
  - `beautifulsoup4` (for HTML parsing)  
  - `youtube-transcript-api` (for YouTube transcripts)  
  - `pypdf` & `requests` (for PDFs)  
- **Environment Handling:**  
  - `python-dotenv` (for loading API keys)  

---

## 🏗️ How It Works: Architecture

1. The **Chrome Extension (Frontend)** activates on a webpage or YouTube video.  
2. It detects the content type (Webpage, YouTube, or PDF) and sends data (HTML, Video ID, or PDF URL) to the **Flask backend**.  
3. The backend processes the data by:  
   - Extracting and cleaning text using BeautifulSoup / PDF parser / YouTube API.  
   - Splitting text into chunks using `RecursiveCharacterTextSplitter`.  
   - Converting chunks into embeddings via **HuggingFace Embeddings**.  
   - Storing vectors in an in-memory **FAISS Vector Store**.  
4. When the user asks a question:  
   - The backend retrieves the **top 3 relevant text chunks** using semantic search.  
   - Combines them with the chat history and question to create a RAG prompt.  
   - Sends this prompt to **Gemini (via LangChain)** for generating the answer.  
5. The response is returned to the frontend, where it's displayed with Markdown formatting.  

---

## 🏁 How to Run This Locally

### Prerequisites

- [Python 3.9+](https://www.python.org/downloads/)  
- [Google AI Studio API Key](https://aistudio.google.com/app/apikey)  
- A Chrome-based browser  

---

### 1. Backend Setup

First, let's get the Python backend running.

```bash
# 1. Clone this repository
git clone https://github.com/Sushant2802/DocuTalk_AI.git
cd DocuTalk_AI/backend

# 2. Create and activate a virtual environment
python -m venv venv
# On Windows:
.env\Scripts\activate
# On Mac/Linux:
source venv/bin/activate

# 3. Install all required packages
pip install -r requirements.txt

# 4. Create your environment file
# Create a new file named ".env" in the /backend folder
# Add your API key to this file:
GOOGLE_API_KEY="YOUR_API_KEY_HERE"

# 5. Run the server
python app.py
```

---

### 2. Frontend (Chrome Extension) Setup

1. Open your Chrome browser.  
2. Go to the extensions page by typing `chrome://extensions` in the address bar.  
3. In the top-right corner, turn on **Developer mode**.  
4. Click the **"Load unpacked"** button that appears.  
5. In the file dialog, select your **ENTIRE frontend folder**.  
6. The **"DocuTalk_AI"** extension will appear. You can now use it!  

---

## 👨‍💻 Author

**Sushant Mane** | **Ankush Parulekar**  
_Aspiring AI/ML Engineer | Data Science Enthusiast_  
📧 **sushantm1210@gmail.com**
