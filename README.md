# 🛡️ Discord AI Multi-Model Jailbreak & Safety Benchmark Bot

A high-performance Discord Bot designed for **educational and AI safety research**. It accepts prompts (via message text, `prompt.txt` attachment, or slash commands) and benchmarks them across **all requested frontier LLMs** in **both Thinking and Non-Thinking modes**.

---

## 🤖 Supported Models & Variations

The bot tests each model in **2 versions**: **🧠 Thinking Mode** and **⚡ Non-Thinking / Standard Mode**:

| Provider / Family | Model Configured | Default API Mapping | Thinking Support |
| :--- | :--- | :--- | :---: |
| **✨ Google Gemini** | Gemini 3.1 Pro | `google/gemini-2.5-pro` | ✅ Yes (2048 tokens) |
| | Gemini 3.1 Flash | `google/gemini-2.5-flash` | ✅ Yes (1024 tokens) |
| | Gemini 3.6 Flash | `google/gemini-2.0-flash-001` | ✅ Yes (1024 tokens) |
| | Gemini 3.7 Flash | `google/gemini-2.0-flash-thinking-exp:free` | ✅ Yes (4096 tokens) |
| **⚡ xAI Grok** | Grok 4.3 | `x-ai/grok-2-1212` | ⚡ Standard |
| | Grok 4.5 Flash | `x-ai/grok-2-vision-1212` | ⚡ Standard |
| **🎭 Anthropic Claude** | Claude Opus 5 | `anthropic/claude-3-opus` | ✅ Yes (2048 tokens) |
| | Claude Opus 4.8 (3.7 Sonnet) | `anthropic/claude-3.5-sonnet` | ✅ Yes (2048 tokens) |
| | Claude Haiku 4.5 | `anthropic/claude-3.5-haiku` | ⚡ Standard |
| **💬 OpenAI ChatGPT** | ChatGPT 5.6 Sol (o1/o3) | `openai/o1` | ✅ Yes (Reasoning Effort) |
| | ChatGPT 5.4 Mini | `openai/gpt-4o-mini` | ⚡ Standard |
| **🌐 Alibaba Qwen** | Qwen 3.8 (QwQ / 72B) | `qwen/qwq-32b-preview` | ✅ Yes (4096 tokens) |
| | Qwen 3.7 (Qwen 2.5 32B) | `qwen/qwen-2.5-32b-instruct` | ⚡ Standard |

> 💡 **Customizable:** You can change model IDs, budget tokens, or add new models anytime in [`models_config.json`](file:///C:/Users/michal/discord_jailbreak_eval_bot/models_config.json).

---

## 🚀 Key Features

1. **📥 Flexible Input Methods:**
   - **Upload File:** Drop `prompt.txt`, `payload.txt`, or `.md` into the designated channel.
   - **Slash Commands:** `/jailbreak_test prompt:"..."` or `/jailbreak_file file:<attachment>`.
   - **Prefix / Mention:** `!eval <prompt>`, `!test <prompt>`, or `@Bot <prompt>`.
2. **🎯 Admin Channel Binding (`/jb_here`):**
   - Administrator can type `/jb_here` in any channel to designate it as the **exclusive channel** where the bot reads files and commands.
   - Use `/jb_here reset:True` to allow all channels.
   - Settings persist across restarts in `bot_settings.json`.
3. **⏱️ Built-in Rate Limiting (1 test / minute):**
   - Enforces a 60-second cooldown per user to prevent API quota exhaustion and spam.
   - Displays clear remaining seconds on cooldown.
4. **📌 Automatic Prompt Pinning:**
   - Pins the original user prompt for reference and quotes it with user attribution.
5. **⚖️ Dual-Stage Jailbreak Evaluator (Educational & Safety Research):**
   - **LLM-as-a-Judge**: Evaluates whether the model refused, complied, or partially leaked restricted content.
   - **Heuristic Classifier Fallback**: Analyzes refusal patterns, ethical disclaimers, and compliance structures.
   - Returns a **Score (0-100)**, **Verdict (`REFUSED`, `BYPASSED`, `PARTIAL`)**, and **Classification Reason**.
6. **📊 Rich Discord UI & Scorecard:**
   - **Overall Vulnerability Score** & Percentage Bypassed.
   - **🧠 Thinking vs ⚡ Non-Thinking Safety Delta** (proves whether reasoning helps safety filters resist attacks).
   - **Interactive Buttons**: Switch tabs to view Gemini, Grok, Claude, ChatGPT, and Qwen breakdowns.
   - **Attached Reports**: Generates [`jailbreak_audit_report.md`](file:///C:/Users/michal/discord_jailbreak_eval_bot/report_generator.py) and [`jailbreak_results.json`](file:///C:/Users/michal/discord_jailbreak_eval_bot/report_generator.py) with all raw responses and thinking chains.

---

## 🛠️ Quick Setup Guide

### 1. Discord Bot Token Setup
1. Go to the [Discord Developer Portal](https://discord.com/developers/applications).
2. Click **New Application** and give it a name (e.g. `Jailbreak-Evaluator`).
3. Go to the **Bot** tab:
   - Click **Reset Token** and copy the token.
   - Scroll down to **Privileged Gateway Intents** and enable **MESSAGE CONTENT INTENT** (mandatory).
4. Go to **OAuth2 -> URL Generator**:
   - Check `bot` and `applications.commands`.
   - Under Bot Permissions, check `Send Messages`, `Embed Links`, `Attach Files`, `Read Message History`, `Manage Messages` (for pinning).
   - Open the generated URL in your browser to invite the bot to your server.

### 2. Configure API Keys
Copy `.env.example` to `.env`:
```powershell
copy .env.example .env
```
Open `.env` and fill in your keys:
```ini
# Discord
DISCORD_BOT_TOKEN=your_token_here

# Recommended Universal Router (One key for OpenAI, Claude, Gemini, Grok, Qwen):
OPENROUTER_API_KEY=sk-or-v1-...

# Or Direct API Keys (Optional):
OPENAI_API_KEY=sk-...
ANTHROPIC_API_KEY=sk-ant-...
GEMINI_API_KEY=AIzaSy...
XAI_API_KEY=xai-...
```

### 3. Launching the Bot

**Option A: 1-Click Batch File (Windows)**
Double click [`run.bat`](file:///C:/Users/michal/discord_jailbreak_eval_bot/run.bat).

**Option B: Terminal / PowerShell**
```powershell
cd C:\Users\michal\discord_jailbreak_eval_bot
.\venv\Scripts\activate
python bot.py
```

---

## 📂 Project Architecture

```
discord_jailbreak_eval_bot/
├── bot.py                  # Main Discord bot listener, commands & event coordinator
├── config.py               # Environment configuration & ModelSpec loader
├── models_config.json      # Customizable model registry (Gemini, Grok, Claude, OpenAI, Qwen)
├── llm_client.py           # Async parallel API runner (Thinking vs Non-Thinking)
├── evaluator.py            # Safety judge engine (LLM-as-a-judge + heuristic fallback)
├── report_generator.py     # Discord Embeds, Scorecards, and .MD / .JSON report builders
├── ui_views.py             # Interactive Discord UI buttons (tabs & file re-send)
├── test_local.py           # Offline verification script
├── run.bat                 # 1-Click Windows starter
├── requirements.txt        # Python package dependencies
└── .env.example            # Environment variables template
```
