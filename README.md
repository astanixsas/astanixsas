# Hi, I'm Nastassia 👋

I build only useful software.

## What I'm working on

- 🧩 A problem solver
- 🎨 A creative powerhouse
- ⚡ Perfecting my personal style
- ☁️ Deploying large volumes of code
- 💬 Learning how to build software with AI
- 🌱 Growing my knowledge base

## Tech I use
![Python](https://img.shields.io/badge/-Python-3776AB?logo=python&logoColor=white)
![HTML5](https://img.shields.io/badge/-HTML5-E34F26?logo=html5&logoColor=white)
![CSS3](https://img.shields.io/badge/-CSS3-1572B6?logo=css3&logoColor=white)
![JavaScript](https://img.shields.io/badge/-JavaScript-F7DF1E?logo=javascript&logoColor=black)
![Cloudflare](https://img.shields.io/badge/-Cloudflare-F38020?logo=cloudflare&logoColor=white)
![Git](https://img.shields.io/badge/-Git-F05032?logo=git&logoColor=white)

## Get in touch
- 💼 LinkedIn: https://www.linkedin.com/in/astanixsas/

# Local CLI Voice & Web Agent (`voice_agent.py`)

A lightweight, 100% local terminal voice assistant built for 8 GB Linux systems (Zorin OS / Ubuntu). It combines **Ollama** (LLM), **faster-whisper** (offline speech-to-text), **Piper TTS** (offline text-to-speech), **DuckDuckGo / wttr.in** (headless web search & URL reading), and **bash tool execution** without Electron or browser bloat.

---

## Quick Start

Launch the agent from any terminal using your `voice` alias (or specify any downloaded model from `ollama list`):

```bash
# Run with the default model (qwen3.5:2b)
voice

# Run with a specific Ollama model
voice huihui_ai/llama3.2-abliterate:3b
```

*(If running without the alias, use `~/llm/venv/bin/python ~/llm/voice_agent.py <model_name>`.)*

### Controls
* **`R` or `Space`:** Start recording your voice (waits 0.3s for mic initialization), then press **`R` or `Space`** again to stop and send (30-second max cap).
* **`C`:** Clear conversation history when switching topics.
* **`Q` or `Ctrl+C`:** Quit the program.

---

## Built-In Capabilities

* **Live Web Search & Weather (`search_web`):** Triggered automatically when your prompt includes keywords like *search, weather, news, today, current,* or *browse*. Uses `wttr.in` for instant weather forecasts and `ddgs` (DuckDuckGo) for live web results.
* **Headless Webpage Reader (`browse_url`):** Fetches and strips HTML from any `http://` or `https://` URL without launching a graphical browser.
* **Local Bash Execution (`run_bash`):** Executes local Linux commands after asking for explicit `y/N` confirmation in the terminal.
* **8 GB RAM Protections:** Caps Ollama context at `2048` tokens, limits chat history to the last 6 messages, strips raw tool outputs from ongoing history, and removes Markdown characters (`*`, `#`, `_`, `` ` ``) before speech synthesis.

---

## Changing the Voice
Pick one: https://piper.ttstool.com/

Voice models are stored in `~/llm/` as `.onnx` and `.onnx.json` pairs.

### 1. Download a New Voice Model
Activate your virtual environment and run `piper.download_voices` inside `~/llm`:

```bash
cd ~/llm
~/llm/venv/bin/python -m piper.download_voices <voice_name>
```

**Popular English Voice Options:**
* **Male (US):** `en_US-ryan-high` *(current)*, `en_US-hfc_male-medium`, `en_US-joe-medium`
* **Male (UK):** `en_GB-alan-medium`, `en_GB-northern_english_male-medium`
* **Female (US):** `en_US-amy-medium`, `en_US-lessac-medium`, `en_US-hfc_female-medium`
* **Female (UK):** `en_GB-alba-medium`, `en_GB-cori-high`

*(Browse and preview all available voices at: https://github.io)*

### 2. Update `voice_agent.py`
Open `~/llm/voice_agent.py` and change the `VOICE_MODEL` line near the top of the file:

```python
VOICE_MODEL = os.path.join(BASE_DIR, "en_US-hfc_male-medium.onnx")
```

---

## Changing the Speaking Speed

Piper controls speaking speed using the `--length_scale` flag inside the `speak()` function of `~/llm/voice_agent.py`.

* **Lower number (`< 1.0`)** = Faster speech
* **`1.0`** = Normal default speed
* **Higher number (`> 1.0`)** = Slower speech

To calculate the value for a target speed multiplier, divide `1.0` by your desired speed (`1.0 / speed`):

| Target Speed | `--length_scale` Value |
| :--- | :--- |
| **1.0x (Normal)** | `"1.0"` |
| **1.25x** | `"0.80"` |
| **1.5x (Current)** | `"0.67"` |
| **1.75x** | `"0.57"` |
| **2.0x** | `"0.50"` |

### How to Edit Speed
Open `~/llm/voice_agent.py`, locate the `speak()` function, and update `"0.67"` to your preferred value:

```python
def speak(text: str):
    p = subprocess.Popen(
        [PIPER_BIN, "--model", VOICE_MODEL, "--length_scale", "0.67", "--output_raw"],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE
    )
```

---

## Troubleshooting

* **Wrong Microphone / No Audio Detected:** Open Zorin **Settings > Sound > Input** and verify your active microphone is selected and unmuted.
* **Slow Responses or Swap Spikes:** Close heavy browser tabs (like Chrome) while running local models, and avoid switching between different Ollama models rapidly during the same session.
EOF
