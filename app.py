import os
import uuid
import datetime
from flask import Flask, request, jsonify, render_template_string, send_from_directory
from pypdf import PdfReader
from gtts import gTTS
from twilio.rest import Client
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from langchain_groq import ChatGroq
from langchain_core.tools import tool
from langchain.agents import create_tool_calling_agent, AgentExecutor
from langchain_core.prompts import ChatPromptTemplate

app = Flask(__name__)

# Folders setup
AUDIO_DIR = "static/audio"
UPLOAD_DIR = "uploads"
os.makedirs(AUDIO_DIR, exist_ok=True)
os.makedirs(UPLOAD_DIR, exist_ok=True)

# ==========================================
# 1. API KEYS (Render Environment Variables se)
# ==========================================
GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "")
TWILIO_ACCOUNT_SID = os.environ.get("TWILIO_ACCOUNT_SID", "")
TWILIO_AUTH_TOKEN = os.environ.get("TWILIO_AUTH_TOKEN", "")
TWILIO_PHONE_NUMBER = os.environ.get("TWILIO_PHONE_NUMBER", "")

llm = ChatGroq(
    model="llama-3.1-8b-instant",
    temperature=0.7,
    groq_api_key=GROQ_API_KEY
)

# ==========================================
# 2. REAL RAG + ML KNOWLEDGE BASE
# ==========================================
def load_initial_documents(pdf_path="notes.pdf"):
    chunks = [
        "Debasish Odisha se hain aur Python, Node.js, web apps aur AI projects banate hain.",
        "RAG ka matlab Retrieval-Augmented Generation hota hai, jo LLM ko notes/PDF dekhkar sahi jawab dene deta hai.",
        "Agentic AI wo system hai jo khud soch sakta hai, tools use kar sakta hai aur step-by-step kaam karta hai.",
        "HisabKitaab AI ek Hinglish voice-enabled expense tracking aur math practice app hai."
    ]
    if os.path.exists(pdf_path):
        try:
            reader = PdfReader(pdf_path)
            full_text = "\n".join([page.extract_text() or "" for page in reader.pages])
            chunk_size = 500
            pdf_chunks = [
                full_text[i:i + chunk_size].strip()
                for i in range(0, len(full_text), chunk_size)
                if len(full_text[i:i + chunk_size].strip()) > 30
            ]
            chunks.extend(pdf_chunks)
        except Exception as e:
            print(f"[RAG Error]: {e}")
    return chunks

all_chunks = load_initial_documents("notes.pdf")
vectorizer = TfidfVectorizer()
chunk_vectors = vectorizer.fit_transform(all_chunks)

def rebuild_rag_index(new_pdf_path):
    global all_chunks, vectorizer, chunk_vectors
    try:
        reader = PdfReader(new_pdf_path)
        full_text = "\n".join([page.extract_text() or "" for page in reader.pages])
        chunk_size = 500
        pdf_chunks = [
            full_text[i:i + chunk_size].strip()
            for i in range(0, len(full_text), chunk_size)
            if len(full_text[i:i + chunk_size].strip()) > 30
        ]
        if not pdf_chunks:
            return False, "Is PDF mein readable text nahi mila (scanned image PDF ho sakti hai)."
        all_chunks.extend(pdf_chunks)
        vectorizer = TfidfVectorizer()
        chunk_vectors = vectorizer.fit_transform(all_chunks)
        return True, f"PDF seekh li gayi! ({len(pdf_chunks)} naye chunks add hue)"
    except Exception as e:
        return False, f"PDF padhne mein error: {e}"

latest_audio_file = {"url": None}
chat_history = []

# ==========================================
# 3. AGENT KE TOOLS (RAG + Voice + Save + Calling)
# ==========================================
@tool
def search_rag_knowledge(query: str) -> str:
    """Jab user kisi personal info, project, ya upload ki gayi PDF ke content ke baare mein pooche, tab ML search se top 2 relevant chunks nikalta hai."""
    query_vec = vectorizer.transform([query])
    similarities = cosine_similarity(query_vec, chunk_vectors)[0]
    top_indices = similarities.argsort()[-2:][::-1]
    results = [all_chunks[idx] for idx in top_indices if similarities[idx] > 0.08]
    if results:
        return "RAG Knowledge Base se mila data:\n- " + "\n- ".join(results)
    return "Notes/PDF mein is topic par kuch exact match nahi mila."

@tool
def speak_text(text: str, language: str = "hi") -> str:
    """Jab user bolkar sunane ko kahe (shayari, jawab, ya greeting), tab sahi language ('hi' for Hindi/Hinglish, 'en' for English, 'or' for Odia) mein MP3 audio banata hai."""
    try:
        lang_code = language.lower().strip()
        if lang_code not in ["hi", "en", "or"]:
            lang_code = "hi"
        filename = f"voice_{uuid.uuid4().hex[:8]}.mp3"
        filepath = os.path.join(AUDIO_DIR, filename)
        tts = gTTS(text=text, lang=lang_code, slow=False)
        tts.save(filepath)
        latest_audio_file["url"] = f"/static/audio/{filename}"
        return f"Audio ({lang_code}) ready ho gaya hai."
    except Exception:
        try:
            filename = f"voice_{uuid.uuid4().hex[:8]}.mp3"
            filepath = os.path.join(AUDIO_DIR, filename)
            tts = gTTS(text=text, lang="hi", slow=False)
            tts.save(filepath)
            latest_audio_file["url"] = f"/static/audio/{filename}"
            return "Audio ready ho gaya hai (fallback voice)."
        except Exception as e2:
            return f"Audio banane mein error: {e2}"

@tool
def save_note_to_file(content: str) -> str:
    """Jab user koi shayari, summary ya note save karne ko kahe, tab usse 'bot_output.txt' mein save karta hai."""
    try:
        timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
        with open("bot_output.txt", "a", encoding="utf-8") as f:
            f.write(f"\n--- [{timestamp}] ---\n{content}\n")
        return "Note 'bot_output.txt' mein save ho gaya hai."
    except Exception as e:
        return f"File save karne mein error: {e}"

@tool
def make_phone_call(to_number: str, message: str) -> str:
    """Jab user kisi phone number par call karke koi message bolne ko kahe, tab Twilio ke zariye real phone call lagata hai. to_number country code ke saath hona chahiye (e.g. +919876543210)."""
    if not (TWILIO_ACCOUNT_SID and TWILIO_AUTH_TOKEN and TWILIO_PHONE_NUMBER):
        return (
            "Twilio credentials set nahi hain. Call lagane ke liye Render Environment Variables mein "
            "TWILIO_ACCOUNT_SID, TWILIO_AUTH_TOKEN, aur TWILIO_PHONE_NUMBER add karein."
        )
    try:
        client = Client(TWILIO_ACCOUNT_SID, TWILIO_AUTH_TOKEN)
        safe_msg = message.replace("&", "and").replace("<", "").replace(">", "")
        twiml = f"<Response><Say language='hi-IN'>{safe_msg}</Say></Response>"
        call = client.calls.create(
            twiml=twiml,
            to=to_number.strip(),
            from_=TWILIO_PHONE_NUMBER.strip()
        )
        return f"Call successfully laga di gayi hai {to_number} par! (Call SID: {call.sid})"
    except Exception as e:
        return f"Call lagane mein error aaya: {e}"

tools = [search_rag_knowledge, speak_text, save_note_to_file, make_phone_call]

# ==========================================
# 4. AGENT BRAIN (Multilingual: Odia/Hindi/English + Calling)
# ==========================================
prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        "Tum ek smart, friendly Agentic AI assistant ho jo Odia (ଓଡ଼ିଆ), Hindi/Hinglish, aur English — teeno languages mein natural baat karta hai.\n"
        "Rules:\n"
        "1. Jis language mein user baat kare (ya jo language maange), usi language mein jawab do.\n"
        "2. Agar user personal notes, projects, ya uploaded PDF ke baare mein pooche, to pehle 'search_rag_knowledge' tool chalao.\n"
        "3. Agar user shayari likhne aur sunane ko kahe, ya bolkar jawab sunna chahe, to pehle content likho aur phir 'speak_text' tool chalao sahi language code ke saath ('or' Odia, 'hi' Hindi/Hinglish, 'en' English).\n"
        "4. Agar user koi text save karne ko kahe, to 'save_note_to_file' chalao.\n"
        "5. Agar user kisi number par phone call karne ko kahe, to 'make_phone_call' tool chalao (country code +91 ke saath).\n"
        "Jawab hamesha warm, clear aur natural rakho."
    ),
    ("placeholder", "{chat_history}"),
    ("human", "{input}"),
    ("placeholder", "{agent_scratchpad}"),
])

agent = create_tool_calling_agent(llm, tools, prompt)
agent_executor = AgentExecutor(agent=agent, tools=tools, verbose=True)

# ==========================================
# 5. HTML / CSS / JS UI (Single File)
# ==========================================
HTML_PAGE = """
<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0"/>
  <title>Agentic AI (Odia • Hindi • English • Calling)</title>
  <style>
    * { box-sizing: border-box; font-family: system-ui, -apple-system, sans-serif; }
    body { margin: 0; background: #0f172a; color: #f8fafc; display: flex; flex-direction: column; height: 100vh; }
    header { padding: 14px 18px; background: #1e293b; border-bottom: 1px solid #334155; display: flex; justify-content: space-between; align-items: center; }
    header h1 { margin: 0; font-size: 16px; color: #38bdf8; }
    header span { font-size: 12px; color: #94a3b8; }
    #chat { flex: 1; overflow-y: auto; padding: 16px; display: flex; flex-direction: column; gap: 12px; }
    .msg { max-width: 85%; padding: 10px 14px; border-radius: 14px; line-height: 1.5; white-space: pre-wrap; font-size: 14px; }
    .user { align-self: flex-end; background: #2563eb; color: #fff; border-bottom-right-radius: 4px; }
    .bot { align-self: flex-start; background: #1e293b; border: 1px solid #334155; border-bottom-left-radius: 4px; }
    audio { margin-top: 8px; width: 100%; height: 34px; }
    #controls { padding: 10px 12px; background: #1e293b; border-top: 1px solid #334155; display: flex; gap: 8px; align-items: center; flex-wrap: nowrap; }
    select, input, button { border-radius: 10px; border: 1px solid #334155; outline: none; font-size: 14px; }
    select { background: #0f172a; color: #f8fafc; padding: 10px 6px; }
    input[type="text"] { flex: 1; min-width: 0; background: #0f172a; color: #f8fafc; padding: 10px 12px; }
    button { background: #38bdf8; color: #0f172a; font-weight: 600; padding: 10px 14px; cursor: pointer; border: none; }
    button.pdf-btn { background: #475569; color: #fff; padding: 10px 10px; }
    button:disabled { opacity: 0.5; }
  </style>
</head>
<body>
  <header>
    <h1>🤖 Agentic AI (RAG + ML + Voice + Call)</h1>
    <span>Odia • Hindi • English</span>
  </header>

  <div id="chat">
    <div class="msg bot">Namaskar! Main aapka Agentic AI hoon. 📄 PDF upload karein, Odia (ଓଡ଼ିଆ), Hindi/Hinglish, ya English mein baat karein, shayari sunein, ya kisi number par call lagwayein!</div>
  </div>

  <div id="controls">
    <input type="file" id="pdfInput" accept=".pdf" style="display:none" onchange="uploadPDF()" />
    <button type="button" class="pdf-btn" onclick="document.getElementById('pdfInput').click()" title="Upload PDF">📄</button>
    <select id="lang" title="Language">
      <option value="Auto">Auto</option>
      <option value="Odia">Odia</option>
      <option value="Hindi">Hindi</option>
      <option value="English">English</option>
    </select>
    <input id="input" type="text" placeholder="Type message or call command..." />
    <button id="sendBtn" onclick="sendMsg()">Send</button>
  </div>

  <script>
    const chat = document.getElementById("chat");
    const input = document.getElementById("input");
    const langSel = document.getElementById("lang");
    const sendBtn = document.getElementById("sendBtn");

    input.addEventListener("keydown", (e) => {
      if (e.key === "Enter") sendMsg();
    });

    function addMessage(text, who, audioUrl = null) {
      const div = document.createElement("div");
      div.className = "msg " + who;
      div.textContent = text;
      if (audioUrl) {
        const audio = document.createElement("audio");
        audio.controls = true;
        audio.autoplay = true;
        audio.src = audioUrl + "?t=" + Date.now();
        div.appendChild(audio);
      }
      chat.appendChild(div);
      chat.scrollTop = chat.scrollHeight;
    }

    async function uploadPDF() {
      const fileInput = document.getElementById("pdfInput");
      const file = fileInput.files[0];
      if (!file) return;

      addMessage(`📄 Uploading PDF: ${file.name}...`, "user");
      const formData = new FormData();
      formData.append("file", file);

      try {
        const res = await fetch("/upload", { method: "POST", body: formData });
        const data = await res.json();
        addMessage(data.message, "bot");
      } catch (err) {
        addMessage("Upload error: " + err, "bot");
      } finally {
        fileInput.value = "";
      }
    }

    async function sendMsg() {
      const text = input.value.trim();
      if (!text) return;
      const lang = langSel.value;
      const fullPrompt = lang === "Auto" ? text : `[Reply in ${lang}] ${text}`;

      addMessage(text, "user");
      input.value = "";
      sendBtn.disabled = true;

      try {
        const res = await fetch("/chat", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ message: fullPrompt })
        });
        const data = await res.json();
        addMessage(data.reply, "bot", data.audio_url);
      } catch (err) {
        addMessage("Connection error: " + err, "bot");
      } finally {
        sendBtn.disabled = false;
      }
    }
  </script>
</body>
</html>
"""

# ==========================================
# 6. ROUTES
# ==========================================
@app.route("/")
def home():
    return render_template_string(HTML_PAGE)

@app.route("/static/audio/<path:filename>")
def serve_audio(filename):
    return send_from_directory(AUDIO_DIR, filename)

@app.route("/upload", methods=["POST"])
def upload_pdf():
    if "file" not in request.files:
        return jsonify({"ok": False, "message": "Koi file select nahi ki gayi."})
    file = request.files["file"]
    if not file.filename.lower().endswith(".pdf"):
        return jsonify({"ok": False, "message": "Sirf .pdf file upload karein."})

    save_path = os.path.join(UPLOAD_DIR, f"{uuid.uuid4().hex[:8]}_{file.filename}")
    file.save(save_path)
    ok, msg = rebuild_rag_index(save_path)
    return jsonify({"ok": ok, "message": msg})

@app.route("/chat", methods=["POST"])
def chat():
    data = request.get_json() or {}
    user_msg = data.get("message", "").strip()
    if not user_msg:
        return jsonify({"reply": "Kuch message likhein.", "audio_url": None})

    latest_audio_file["url"] = None

    try:
        result = agent_executor.invoke({
            "input": user_msg,
            "chat_history": chat_history
        })
        reply = result["output"]

        chat_history.append(("human", user_msg))
        chat_history.append(("ai", reply))
        if len(chat_history) > 6:
            del chat_history[:-6]

        return jsonify({
            "reply": reply,
            "audio_url": latest_audio_file["url"]
        })
    except Exception as e:
        return jsonify({"reply": f"Error: {str(e)}", "audio_url": None})

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)
            olor: #f8fafc; padding: 10px 6px; }
    input[type="text"] { flex: 1; min-width: 0; background: #0f172a; color: #f8fafc; padding: 10px 12px; }
    button { background: #38bdf8; color: #0f172a; font-weight: 600; padding: 10px 14px; cursor: pointer; border: none; }
    button.pdf-btn { background: #475569; color: #fff; padding: 10px 10px; }
    button:disabled { opacity: 0.5; }
  </style>
</head>
<body>
  <header>
    <h1>🤖 Agentic AI (RAG + ML + Voice + Call)</h1>
    <span>Odia • Hindi • English</span>
  </header>

  <div id="chat">
    <div class="msg bot">Namaskar! Main aapka Agentic AI hoon. 📄 PDF upload karein, Odia (ଓଡ଼ିଆ), Hindi/Hinglish, ya English mein baat karein, shayari sunein, ya kisi number par call lagwayein!</div>
  </div>

  <div id="controls">
    <input type="file" id="pdfInput" accept=".pdf" style="display:none" onchange="uploadPDF()" />
    <button type="button" class="pdf-btn" onclick="document.getElementById('pdfInput').click()" title="Upload PDF">📄</button>
    <select id="lang" title="Language">
      <option value="Auto">Auto</option>
      <option value="Odia">Odia</option>
      <option value="Hindi">Hindi</option>
      <option value="English">English</option>
    </select>
    <input id="input" type="text" placeholder="Type message or call command..." />
    <button id="sendBtn" onclick="sendMsg()">Send</button>
  </div>

  <script>
    const chat = document.getElementById("chat");
    const input = document.getElementById("input");
    const langSel = document.getElementById("lang");
    const sendBtn = document.getElementById("sendBtn");

    input.addEventListener("keydown", (e) => {
      if (e.key === "Enter") sendMsg();
    });

    function addMessage(text, who, audioUrl = null) {
      const div = document.createElement("div");
      div.className = "msg " + who;
      div.textContent = text;
      if (audioUrl) {
        const audio = document.createElement("audio");
        audio.controls = true;
        audio.autoplay = true;
        audio.src = audioUrl + "?t=" + Date.now();
        div.appendChild(audio);
      }
      chat.appendChild(div);
      chat.scrollTop = chat.scrollHeight;
    }

    async function uploadPDF() {
      const fileInput = document.getElementById("pdfInput");
      const file = fileInput.files[0];
      if (!file) return;

      addMessage(`📄 Uploading PDF: ${file.name}...`, "user");
      const formData = new FormData();
      formData.append("file", file);

      try {
        const res = await fetch("/upload", { method: "POST", body: formData });
        const data = await res.json();
        addMessage(data.message, "bot");
      } catch (err) {
        addMessage("Upload error: " + err, "bot");
      } finally {
        fileInput.value = "";
      }
    }

    async function sendMsg() {
      const text = input.value.trim();
      if (!text) return;
      const lang = langSel.value;
      const fullPrompt = lang === "Auto" ? text : `[Reply in ${lang}] ${text}`;

      addMessage(text, "user");
      input.value = "";
      sendBtn.disabled = true;

      try {
        const res = await fetch("/chat", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ message: fullPrompt })
        });
        const data = await res.json();
        addMessage(data.reply, "bot", data.audio_url);
      } catch (err) {
        addMessage("Connection error: " + err, "bot");
      } finally {
        sendBtn.disabled = false;
      }
    }
  </script>
</body>
</html>
"""

# ==========================================
# 6. ROUTES
# ==========================================
@app.route("/")
def home():
    return render_template_string(HTML_PAGE)

@app.route("/static/audio/<path:filename>")
def serve_audio(filename):
    return send_from_directory(AUDIO_DIR, filename)

@app.route("/upload", methods=["POST"])
def upload_pdf():
    if "file" not in request.files:
        return jsonify({"ok": False, "message": "Koi file select nahi ki gayi."})
    file = request.files["file"]
    if not file.filename.lower().endswith(".pdf"):
        return jsonify({"ok": False, "message": "Sirf .pdf file upload karein."})

    save_path = os.path.join(UPLOAD_DIR, f"{uuid.uuid4().hex[:8]}_{file.filename}")
    file.save(save_path)
    ok, msg = rebuild_rag_index(save_path)
    return jsonify({"ok": ok, "message": msg})

@app.route("/chat", methods=["POST"])
def chat():
    data = request.get_json() or {}
    user_msg = data.get("message", "").strip()
    if not user_msg:
        return jsonify({"reply": "Kuch message likhein.", "audio_url": None})

    latest_audio_file["url"] = None

    try:
        result = agent_executor.invoke({
            "input": user_msg,
            "chat_history": chat_history
        })
        reply = result["output"]

        chat_history.append(("human", user_msg))
        chat_history.append(("ai", reply))
        if len(chat_history) > 6:
            del chat_history[:-6]

        return jsonify({
            "reply": reply,
            "audio_url": latest_audio_file["url"]
        })
    except Exception as e:
        return jsonify({"reply": f"Error: {str(e)}", "audio_url": None})

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)
