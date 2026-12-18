import os
import uuid
import datetime
import smtplib
from email.mime.text import MIMEText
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
TWILIO_WHATSAPP_NUMBER = os.environ.get("TWILIO_WHATSAPP_NUMBER", "whatsapp:+14155238886")
EMAIL_USER = os.environ.get("EMAIL_USER", "")
EMAIL_PASS = os.environ.get("EMAIL_PASS", "")

llm = ChatGroq(
    model="openai/gpt-oss-20b",
    temperature=0.7,
    groq_api_key=GROQ_API_KEY
)

# ==========================================
# 2. REAL RAG + ML KNOWLEDGE BASE (PDF + TXT)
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

def rebuild_rag_index(file_path):
    global all_chunks, vectorizer, chunk_vectors
    try:
        ext = os.path.splitext(file_path)[1].lower()
        if ext == ".pdf":
            reader = PdfReader(file_path)
            full_text = "\n".join([page.extract_text() or "" for page in reader.pages])
        elif ext == ".txt":
            with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
                full_text = f.read()
        else:
            return False, "Sirf .pdf ya .txt file upload karein."

        chunk_size = 500
        new_chunks = [
            full_text[i:i + chunk_size].strip()
            for i in range(0, len(full_text), chunk_size)
            if len(full_text[i:i + chunk_size].strip()) > 30
        ]
        if not new_chunks:
            return False, "Is file mein readable text nahi mila (scanned image PDF ho sakti hai)."
        all_chunks.extend(new_chunks)
        vectorizer = TfidfVectorizer()
        chunk_vectors = vectorizer.fit_transform(all_chunks)
        return True, f"File seekh li gayi! ({len(new_chunks)} naye chunks add hue)"
    except Exception as e:
        return False, f"File padhne mein error: {e}"

def generate_tts_audio(text: str, lang_code: str = "hi"):
    """Har jawab ko MP3 voice mein convert karta hai."""
    try:
        code = lang_code.lower().strip()
        if code not in ["hi", "en", "or"]:
            code = "hi"
        # Audio mein markdown symbols (*, #, `) clean karna
        clean_text = text.replace("*", "").replace("#", "").replace("`", "")[:400]
        filename = f"voice_{uuid.uuid4().hex[:8]}.mp3"
        filepath = os.path.join(AUDIO_DIR, filename)
        tts = gTTS(text=clean_text, lang=code, slow=False)
        tts.save(filepath)
        return f"/static/audio/{filename}"
    except Exception:
        try:
            filename = f"voice_{uuid.uuid4().hex[:8]}.mp3"
            filepath = os.path.join(AUDIO_DIR, filename)
            tts = gTTS(text=text[:400], lang="hi", slow=False)
            tts.save(filepath)
            return f"/static/audio/{filename}"
        except Exception:
            return None

latest_audio_file = {"url": None}
chat_history = []

# ==========================================
# 3. AGENT KE TOOLS (RAG + Voice + Call + SMS + WhatsApp + Email + Video)
# ==========================================
@tool
def search_rag_knowledge(query: str) -> str:
    """Jab user kisi personal info, project, ya upload ki gayi PDF/TXT file ke content ke baare mein pooche, tab ML search se top 2 relevant chunks nikalta hai."""
    query_vec = vectorizer.transform([query])
    similarities = cosine_similarity(query_vec, chunk_vectors)[0]
    top_indices = similarities.argsort()[-2:][::-1]
    results = [all_chunks[idx] for idx in top_indices if similarities[idx] > 0.08]
    if results:
        return "RAG Knowledge Base se mila data:\n- " + "\n- ".join(results)
    return "Notes/Files mein is topic par kuch exact match nahi mila."

@tool
def speak_text(text: str, language: str = "hi") -> str:
    """Jab user bolkar sunane ko kahe (shayari, jawab, ya greeting), tab sahi language ('hi', 'en', 'or') mein MP3 audio banata hai."""
    url = generate_tts_audio(text, language)
    if url:
        latest_audio_file["url"] = url
        return f"Audio ({language}) ready ho gaya hai."
    return "Audio banane mein error aaya."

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
    """Jab user kisi phone number par voice call lagane ko kahe, tab Twilio se call lagata hai. to_number country code ke saath hona chahiye (e.g. +919078580674)."""
    if not (TWILIO_ACCOUNT_SID and TWILIO_AUTH_TOKEN and TWILIO_PHONE_NUMBER):
        return "Twilio credentials (TWILIO_ACCOUNT_SID, TWILIO_AUTH_TOKEN, TWILIO_PHONE_NUMBER) set nahi hain."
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
        return f"Call lagane mein error: {e}"

@tool
def send_sms(to_number: str, message: str) -> str:
    """Jab user kisi phone number par SMS bhejne ko kahe, tab Twilio se SMS bhejta hai. to_number country code ke saath hona chahiye (+91...)."""
    if not (TWILIO_ACCOUNT_SID and TWILIO_AUTH_TOKEN and TWILIO_PHONE_NUMBER):
        return "Twilio credentials set nahi hain."
    try:
        client = Client(TWILIO_ACCOUNT_SID, TWILIO_AUTH_TOKEN)
        msg = client.messages.create(
            body=message,
            from_=TWILIO_PHONE_NUMBER.strip(),
            to=to_number.strip()
        )
        return f"SMS successfully bhej diya gaya {to_number} par! (SID: {msg.sid})"
    except Exception as e:
        return f"SMS bhejne mein error: {e}"

@tool
def send_whatsapp(to_number: str, message: str) -> str:
    """Jab user WhatsApp message bhejne ko kahe, tab Twilio WhatsApp Sandbox se message bhejta hai. to_number country code ke saath (+91...)."""
    if not (TWILIO_ACCOUNT_SID and TWILIO_AUTH_TOKEN):
        return "Twilio credentials set nahi hain."
    try:
        client = Client(TWILIO_ACCOUNT_SID, TWILIO_AUTH_TOKEN)
        num = to_number.strip()
        if not num.startswith("whatsapp:"):
            num = f"whatsapp:{num}"
        from_wa = TWILIO_WHATSAPP_NUMBER.strip()
        if not from_wa.startswith("whatsapp:"):
            from_wa = f"whatsapp:{from_wa}"
        msg = client.messages.create(
            body=message,
            from_=from_wa,
            to=num
        )
        return f"WhatsApp message successfully bhej diya gaya {to_number} par! (SID: {msg.sid})"
    except Exception as e:
        return f"WhatsApp message bhejne mein error: {e}"

@tool
def send_email(to_email: str, subject: str, body: str) -> str:
    """Jab user kisi ko Email bhejne ko kahe, tab Gmail SMTP se Email bhejta hai."""
    if not (EMAIL_USER and EMAIL_PASS):
        return "Email credentials set nahi hain. Render Environment mein EMAIL_USER aur EMAIL_PASS (Gmail App Password) add karein."
    try:
        msg = MIMEText(body)
        msg["Subject"] = subject
        msg["From"] = EMAIL_USER
        msg["To"] = to_email.strip()

        with smtplib.SMTP_SSL("smtp.gmail.com", 465) as server:
            server.login(EMAIL_USER, EMAIL_PASS)
            server.send_message(msg)
        return f"Email successfully bhej diya gaya {to_email} par!"
    except Exception as e:
        return f"Email bhejne mein error: {e}"

@tool
def create_video_room(room_name: str = "") -> str:
    """Jab user video call karne ya video meeting link banane ko kahe, tab free browser video call link (Jitsi Meet) generate karta hai."""
    slug = room_name.strip().replace(" ", "-") if room_name.strip() else f"agentic-ai-{uuid.uuid4().hex[:6]}"
    link = f"https://meet.jit.si/{slug}"
    return f"Video call room ready hai! Dono log is link par click karke join karein:\n{link}"

tools = [
    search_rag_knowledge,
    speak_text,
    save_note_to_file,
    make_phone_call,
    send_sms,
    send_whatsapp,
    send_email,
    create_video_room
]

# ==========================================
# 4. AGENT BRAIN
# ==========================================
prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        "Tum ek smart, friendly Agentic AI assistant ho jo Odia (ଓଡ଼ିଆ), Hindi/Hinglish, aur English — teeno languages mein natural baat karta hai.\n"
        "Rules:\n"
        "1. Jis language mein user baat kare, usi language mein jawab do.\n"
        "2. Personal notes, projects, ya upload ki gayi PDF/TXT files ke liye 'search_rag_knowledge' tool chalao.\n"
        "3. Phone call ke liye 'make_phone_call' (+91 ke saath) chalao.\n"
        "4. SMS ke liye 'send_sms' chalao.\n"
        "5. WhatsApp message ke liye 'send_whatsapp' chalao.\n"
        "6. Email bhejne ke liye 'send_email' chalao.\n"
        "7. Video call / meeting link ke liye 'create_video_room' chalao.\n"
        "8. Note save karne ke liye 'save_note_to_file' chalao.\n"
        "Jawab hamesha chhota, warm, clear aur natural rakho."
    ),
    ("placeholder", "{chat_history}"),
    ("human", "{input}"),
    ("placeholder", "{agent_scratchpad}"),
])

agent = create_tool_calling_agent(llm, tools, prompt)
agent_executor = AgentExecutor(agent=agent, tools=tools, verbose=True)

# ==========================================
# 5. HTML / CSS / JS UI
# ==========================================
HTML_PAGE = """
<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0"/>
  <title>Agentic AI (RAG • Voice • Call • SMS • WA • Email • Video)</title>
  <style>
    * { box-sizing: border-box; font-family: system-ui, -apple-system, sans-serif; }
    body { margin: 0; background: #0f172a; color: #f8fafc; display: flex; flex-direction: column; height: 100vh; }
    header { padding: 12px 14px; background: #1e293b; border-bottom: 1px solid #334155; display: flex; justify-content: space-between; align-items: center; }
    header h1 { margin: 0; font-size: 15px; color: #38bdf8; }
    .voice-toggle { background: #334155; color: #f8fafc; border: none; border-radius: 8px; padding: 6px 10px; font-size: 12px; cursor: pointer; }
    .voice-toggle.on { background: #10b981; color: #052e16; font-weight: 600; }
    #chat { flex: 1; overflow-y: auto; padding: 14px; display: flex; flex-direction: column; gap: 10px; }
    .msg { max-width: 86%; padding: 10px 14px; border-radius: 14px; line-height: 1.45; white-space: pre-wrap; font-size: 14px; word-break: break-word; }
    .user { align-self: flex-end; background: #2563eb; color: #fff; border-bottom-right-radius: 4px; }
    .bot { align-self: flex-start; background: #1e293b; border: 1px solid #334155; border-bottom-left-radius: 4px; }
    audio { margin-top: 8px; width: 100%; height: 34px; }
    #controls { padding: 8px 10px; background: #1e293b; border-top: 1px solid #334155; display: flex; gap: 6px; align-items: center; }
    select, input, button { border-radius: 10px; border: 1px solid #334155; outline: none; font-size: 14px; }
    select { background: #0f172a; color: #f8fafc; padding: 10px 4px; max-width: 78px; }
    input[type="text"] { flex: 1; min-width: 0; background: #0f172a; color: #f8fafc; padding: 10px 10px; }
    button.send-btn { background: #38bdf8; color: #0f172a; font-weight: 600; padding: 10px 12px; cursor: pointer; border: none; }
    button.file-btn { background: #475569; color: #fff; padding: 10px 10px; cursor: pointer; border: none; font-size: 16px; }
    button:disabled { opacity: 0.5; }
  </style>
</head>
<body>
  <header>
    <h1>🤖 Agentic AI Pro</h1>
    <button id="voiceBtn" class="voice-toggle on" onclick="toggleVoice()">🔊 Voice ON</button>
  </header>

  <div id="chat">
    <div class="msg bot">Namaskar! 📄 PDF/TXT upload karein, Odia/Hindi/English mein baat karein, ya bolkar suniye. Main Call, SMS, WhatsApp, Email, aur Video Call link sab kar sakta hoon!</div>
  </div>

  <div id="controls">
    <input type="file" id="fileInput" accept=".pdf,.txt" style="display:none" onchange="uploadFile()" />
    <button type="button" class="file-btn" onclick="document.getElementById('fileInput').click()" title="Upload PDF/TXT">📎</button>
    <select id="lang" title="Language">
      <option value="Auto">Auto</option>
      <option value="Odia">Odia</option>
      <option value="Hindi">Hindi</option>
      <option value="English">English</option>
    </select>
    <input id="input" type="text" placeholder="Message, call, SMS, WA, email..." />
    <button id="sendBtn" class="send-btn" onclick="sendMsg()">Send</button>
  </div>

  <script>
    const chat = document.getElementById("chat");
    const input = document.getElementById("input");
    const langSel = document.getElementById("lang");
    const sendBtn = document.getElementById("sendBtn");
    const voiceBtn = document.getElementById("voiceBtn");
    let voiceEnabled = true;

    function toggleVoice() {
      voiceEnabled = !voiceEnabled;
      voiceBtn.textContent = voiceEnabled ? "🔊 Voice ON" : "🔇 Voice OFF";
      voiceBtn.classList.toggle("on", voiceEnabled);
    }

    input.addEventListener("keydown", (e) => {
      if (e.key === "Enter") sendMsg();
    });

    function addMessage(text, who, audioUrl = null) {
      const div = document.createElement("div");
      div.className = "msg " + who;
      div.textContent = text;
      if (audioUrl && voiceEnabled) {
        const audio = document.createElement("audio");
        audio.controls = true;
        audio.autoplay = true;
        audio.src = audioUrl + "?t=" + Date.now();
        div.appendChild(audio);
      }
      chat.appendChild(div);
      chat.scrollTop = chat.scrollHeight;
    }

    async function uploadFile() {
      const fileInput = document.getElementById("fileInput");
      const file = fileInput.files[0];
      if (!file) return;

      addMessage(`📎 Uploading file: ${file.name}...`, "user");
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
          body: JSON.stringify({
            message: fullPrompt,
            lang: lang,
            voice: voiceEnabled
          })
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
def upload_file():
    if "file" not in request.files:
        return jsonify({"ok": False, "message": "Koi file select nahi ki gayi."})
    file = request.files["file"]
    ext = os.path.splitext(file.filename)[1].lower()
    if ext not in [".pdf", ".txt"]:
        return jsonify({"ok": False, "message": "Sirf .pdf ya .txt file upload karein."})

    save_path = os.path.join(UPLOAD_DIR, f"{uuid.uuid4().hex[:8]}_{file.filename}")
    file.save(save_path)
    ok, msg = rebuild_rag_index(save_path)
    return jsonify({"ok": ok, "message": msg})

@app.route("/chat", methods=["POST"])
def chat():
    data = request.get_json() or {}
    user_msg = data.get("message", "").strip()
    lang = data.get("lang", "Auto")
    voice_on = data.get("voice", True)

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

        # Agar Voice ON hai aur tool ne audio nahi banaya, to har jawab ko voice mein convert karo
        if voice_on and not latest_audio_file["url"]:
            lang_map = {"Odia": "or", "Hindi": "hi", "English": "en"}
            tts_lang = lang_map.get(lang, "hi")
            latest_audio_file["url"] = generate_tts_audio(reply, tts_lang)

        return jsonify({
            "reply": reply,
            "audio_url": latest_audio_file["url"]
        })
    except Exception as e:
        return jsonify({"reply": f"Error: {str(e)}", "audio_url": None})

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)
