import os, sys, tty, termios, subprocess, requests, sounddevice as sd, numpy as np
from bs4 import BeautifulSoup
from faster_whisper import WhisperModel
import ollama

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PIPER_BIN = os.path.join(os.path.dirname(sys.executable), "piper")
VOICE_MODEL = os.path.join(BASE_DIR, "en_US-hfc_male-medium.onnx")

MODEL = sys.argv[1] if len(sys.argv) > 1 else "qwen3.5:2b"
MAX_SECONDS = 30
SAMPLE_RATE = 16000
HEADERS = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64)"}

stt = WhisperModel("tiny.en", device="cpu", compute_type="int8", local_files_only=True)

def getch() -> str:
    fd = sys.stdin.fileno()
    old = termios.tcgetattr(fd)
    try:
        tty.setraw(fd)
        return sys.stdin.read(1)
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old)

def search_web(query: str = "", **kwargs) -> str:
    """Search the live internet for current news, facts, or URLs."""
    q = query or kwargs.get("url") or kwargs.get("command") or ""
    print(f"\n[Searching web: '{q}']", flush=True)
    r = requests.post("https://duckduckgo.com", data={"q": q}, headers=HEADERS, timeout=10)
    soup = BeautifulSoup(r.text, "html.parser")
    results = [a.get_text(" ", strip=True) for a in soup.select(".result__body")[:5]]
    return "\n".join(results)[:2500] or "No search results found."

def browse_url(url: str = "", **kwargs) -> str:
    """Fetch a specific http/https webpage headlessly and return clean text."""
    target = url or kwargs.get("query") or ""
    if not target.startswith("http"):
        return search_web(target)
    print(f"\n[Browsing URL: '{target}']", flush=True)
    r = requests.get(target, timeout=10, headers=HEADERS)
    soup = BeautifulSoup(r.text, "html.parser")
    return " ".join(soup.get_text().split())[:2500]

def run_bash(command: str = "", **kwargs) -> str:
    """Run a local Linux bash command (like find, ls, df) after y/N confirmation."""
    cmd = command or kwargs.get("cmd") or ""
    if not cmd:
        return "No command provided."
    ans = input(f"\n[Run bash? '{cmd}'] (y/N): ")
    if ans.lower() != "y":
        return "User declined command."
    out = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    return (out.stdout + out.stderr)[:2500]

def speak(text: str):
    p = subprocess.Popen(
        [PIPER_BIN, "--model", VOICE_MODEL, "--length_scale", "0.67", "--output_raw"],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE
    )
    raw, _ = p.communicate(text.encode())
    audio = np.frombuffer(raw, dtype=np.int16)
    sd.play(audio, samplerate=22050)
    sd.wait()

def record_toggle() -> np.ndarray:
    chunks = []
    def callback(indata, frames, time_info, status):
        chunks.append(indata.copy())

    with sd.InputStream(samplerate=SAMPLE_RATE, channels=1, dtype="float32", callback=callback):
        print("Recording... Press [R] or [SPACE] to stop.", flush=True)
        while True:
            ch = getch()
            if ch in ("r", "R", " "):
                break
            if ch in ("q", "Q", "\x03"):
                sys.exit(0)
    if not chunks:
        return np.array([], dtype="float32")
    audio = np.concatenate(chunks, axis=0).flatten()[:MAX_SECONDS * SAMPLE_RATE]
    peak = np.max(np.abs(audio))
    if peak < 0.005:
        return np.array([], dtype="float32")
    return audio / peak * 0.9

SYSTEM_PROMPT = (
    "You are a concise voice assistant with live tools: search_web (for news/current info), "
    "browse_url (for reading a URL), and run_bash (for local Linux commands like find or ls). "
    "Always use search_web for current events instead of saying you lack real-time access. "
    "Answer in 2 short sentences without markdown."
)

print(f"Loaded voice agent with model: {MODEL}")
messages = [{"role": "system", "content": SYSTEM_PROMPT}]
TOOLS = [search_web, browse_url, run_bash]
TOOL_MAP = {"search_web": search_web, "browse_url": browse_url, "run_bash": run_bash}

while True:
    print("\nPress [R] or [SPACE] to start speaking (or [Q] to quit)...", flush=True)
    ch = getch()
    if ch in ("q", "Q", "\x03"):
        break
    if ch not in ("r", "R", " "):
        continue

    audio = record_toggle()
    if len(audio) < SAMPLE_RATE * 0.3:
        continue

    segments, _ = stt.transcribe(audio, vad_filter=True, condition_on_previous_text=False)
    prompt = " ".join(s.text for s in segments).strip()
    if len(prompt.strip(" .?!")) < 2:
        continue
    print(f"You: {prompt}")
    messages.append({"role": "user", "content": prompt})

    if len(messages) > 7:
        messages = [messages[0]] + messages[-6:]

    resp = ollama.chat(model=MODEL, messages=messages, tools=TOOLS, options={"num_ctx": 2048})
    if resp.message.tool_calls:
        messages.append(resp.message)
        for call in resp.message.tool_calls:
            fn = TOOL_MAP.get(call.function.name)
            result = fn(**call.function.arguments) if fn else "Unknown tool."
            messages.append({"role": "tool", "content": result})
        resp = ollama.chat(model=MODEL, messages=messages, options={"num_ctx": 2048})

    reply = resp.message.content
    print(f"AI: {reply}")
    messages.append({"role": "assistant", "content": reply})
    speak(reply)

