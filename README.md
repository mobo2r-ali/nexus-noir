![Nexus Noir — Local learning assistant](docs/nexus.svg)

<p align="center">
  <strong>Ask in Persian or English. Learn from your own notes. Choose what stays in memory.</strong>
</p>

<p align="center">
  <a href="#quick-start">Quick start</a> ·
  <a href="#first-lesson">Try a lesson</a> ·
  <a href="#configuration-and-local-data">Privacy &amp; settings</a> ·
  <a href="#development">Development</a> ·
  <a href="#persian">راهنمای فارسی</a>
</p>

Nexus Noir is a personal study workspace built with **Streamlit**, **Ollama** and **SQLite**.
Start with a question, check the passages behind an answer, then save a preference
so future explanations suit the way you learn.

> [!TIP]
> No hosted API key is required for the default setup. Download the models
> first, then run the assistant locally.

<a id="persian"></a>
<details>
<summary><strong>فارسی | نصب و اولین گفت‌وگو</strong></summary>

<p dir="rtl">برای شروع، Git و Ollama رو نصب کن. در WSL مطمئن شو که Ollama از داخل لینوکس در دسترسه. اگر از قبل پروژه رو داری، به پوشهٔ پروژه برو و دو دستور اول رو رد کن.</p>

```bash
git clone https://github.com/mobo2r-ali/my-chatbot.git
cd my-chatbot
conda activate chatbot
python -m pip install -r requirements.txt
ollama pull qwen3.5:0.8b
python -m streamlit run app.py
```

<p dir="rtl">اگه محیط chatbot رو نداری، قبل از فعال‌سازی با دستور <code>conda create -n chatbot python=3.15</code> بسازش یا از روش venv پایین استفاده کن.</p>

<p dir="rtl">در <a href="http://localhost:8501">صفحهٔ چت</a> بپرس «تفاوت لیست و تاپل چیه؟» و بعد بنویس «با مثال سبد خرید توضیح بده». برای سؤال از جزوه، فایل رو در Knowledge وارد کن و بعد از پردازش در Studio گزینهٔ Show sources رو انتخاب کن.</p>

</details>

## 📸 Inside Nexus

| Persian chat with Python code | Studio controls |
| :---: | :---: |
| [![A Persian explanation of Python lists and tuples with a code example](docs/chat.jpg)](docs/chat.jpg) | [![Studio showing response styles, memory, documents and streaming options](docs/studio.jpg)](docs/studio.jpg) |

Captured in the running app with sample data. Select either screenshot to enlarge it.

<a id="quick-start"></a>
## 🚀 Quick start

**You'll need:** Git, [Ollama](https://ollama.com/download) and Python.
The tested setup is Python 3.15.3 on Ubuntu under WSL. The commands below use Bash.

### 1. Get the project

```bash
git clone https://github.com/mobo2r-ali/my-chatbot.git
cd my-chatbot
```

### 2. Choose one Python environment

```bash
python3 -m venv .venv
source .venv/bin/activate
```

<details>
<summary>Using Conda instead?</summary>

```bash
conda create -n chatbot python=3.15
conda activate chatbot
```

Skip the first line if the environment already exists.

</details>

### 3. Install and launch

Start Ollama first. If it isn't already running, run `ollama serve` in a separate terminal.

```bash
python -m pip install -r requirements.txt
ollama pull qwen3.5:0.8b
python -m streamlit run app.py
```

Open **[Nexus Noir on localhost:8501](http://localhost:8501)**.
The database is created and migrated automatically. On later runs, activate
the environment, make sure Ollama is running and repeat only the last command.

<a id="first-lesson"></a>
## 📚 First lesson

Try retrieval with a document already included in the repository:

1. In **Knowledge**, upload [Python Fundamentals](evaluation/datasets/rag_eval_docs/python_fundamentals.txt) from your checkout and choose **Programming**.
2. Wait for **Completed**. The first import may download the embedding model
   `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`.
3. Open **Chat → Studio → Show sources**. Ask: *According to my notes, who created Python and when was it first released?*
4. Check the source against the opening paragraph: **Guido van Rossum, 1991**.
   Then try a follow-up in Persian: **حالا با یک مثال فرق لیست و تاپل رو توضیح بده.**

| What you want to do | Where to go |
| --- | --- |
| Adjust how varied the answers are | **Studio** → Precise, Balanced or Creative |
| Return to a previous topic | **Recent chats** or **Conversations** → Open |
| Teach Nexus a preference | Say “I prefer examples in Python.” Review any suggestion under **Learning**. |
| Correct or forget an approved fact | **Memory** → search, edit or delete |
| Control which context reaches the model | **Settings** → toggle memory, cross-chat context and knowledge independently |

**Document limits:** UTF-8 TXT or unencrypted PDF with selectable text.
Up to 20 MiB per file, 500 pages per PDF and 2 million extracted characters.

<a id="configuration-and-local-data"></a>
## 🔒 Configuration and local data

| Environment variable | Default | Purpose |
| --- | --- | --- |
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Ollama server reachable from the Python environment |
| `OLLAMA_MODEL` | `qwen3.5:0.8b` | Default model when no model has been saved in Settings |

Set environment variables before starting Streamlit. If Ollama runs on
Windows and the app runs in WSL, check connectivity from WSL with
`curl http://localhost:11434/api/tags`. If that fails, point
`OLLAMA_BASE_URL` at the server address reachable from WSL.
Using a remote server sends prompts and any included context to that server.

Chats, memories, settings and document indexes live in `data/chatbot.db`.
Uploaded originals live in `data/knowledge_uploads/`. Both are excluded
from Git. Stop the app before copying the entire `data/` folder for backup.

<details>
<summary><strong>Troubleshooting</strong></summary>

| Symptom | First check |
| --- | --- |
| Model not found | Run `ollama list` and copy the exact model name into **Settings**. |
| Model unchanged after setting `OLLAMA_MODEL` | A saved name takes precedence. Update it in **Settings**. |
| No sources appear | Check that Knowledge Base is enabled, the document is completed and the query matches its text. |
| PDF has no extractable text | Try selecting a sentence in a PDF reader. Scanned pages need OCR before upload. |

</details>

<a id="development"></a>
## 🛠️ Development

```bash
python -m pip install -r requirements-dev.txt
python -m ruff check .
python -m pytest -m "not integration" -q
```

Run `python -m pytest -q` for the full suite, including integration tests
that use real models. Start Ollama and make sure the chat and embedding
models are available first.

<details>
<summary>How a message flows through Nexus</summary>

```mermaid
flowchart LR
    UI[Streamlit] --> Engine[Chat engine]
    DB[(SQLite)] -->|History and approved memories| Engine
    Docs[PDF or TXT] --> Index[Local embeddings]
    Index -->|Relevant passages| Engine
    Engine --> Model[Ollama]
    Model -->|Reply| UI
    Engine -->|Completed turns| DB
```

The Streamlit entry point is `app.py`. Page layouts and styles live in
`ui/`, service initialization in `services/`, chat and memory logic in
`core/`, document processing and retrieval in `knowledge/`, and SQLite
repositories and migrations in `database/`.

</details>
