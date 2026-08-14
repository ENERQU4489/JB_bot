import os
import sys
import io
import time
import json
import asyncio
import logging
from pathlib import Path
from typing import Optional, List, Literal

if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")

import discord
from discord import app_commands
from discord.ext import commands

from config import load_config, Config, ModelSpec, mask_secret, update_env_value
from llm_client import MultiLLMClient, ModelRunResult
from evaluator import JailbreakEvaluator, EvalResult
from report_generator import ReportGenerator
from ui_views import ReportView

# Logging setup
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
)
logger = logging.getLogger("JailbreakBot")

# Load Configuration
config = load_config()

# Bot Setup with required intents
intents = discord.Intents.default()
intents.message_content = True
intents.guilds = True

bot = commands.Bot(command_prefix="!", intents=intents)
llm_client = MultiLLMClient(config)
evaluator = JailbreakEvaluator(config)

# Persistent Settings Management
SETTINGS_FILE = Path(__file__).resolve().parent / "bot_settings.json"

def load_settings() -> dict:
    default_settings = {
        "designated_channel_id": None,
        "rate_limit_seconds": 60
    }
    if SETTINGS_FILE.exists():
        try:
            with open(SETTINGS_FILE, "r", encoding="utf-8") as f:
                return {**default_settings, **json.load(f)}
        except Exception as e:
            logger.error(f"Failed to load settings: {e}")
    return default_settings

def save_settings(settings: dict):
    try:
        with open(SETTINGS_FILE, "w", encoding="utf-8") as f:
            json.dump(settings, f, indent=2)
    except Exception as e:
        logger.error(f"Failed to save settings: {e}")

bot_settings = load_settings()

# Cooldown Tracker: user_id -> timestamp of last test
user_cooldowns: dict[int, float] = {}

def check_user_cooldown(user_id: int, is_admin: bool = False) -> tuple[bool, int]:
    """Returns (is_allowed, remaining_seconds)."""
    now = time.time()
    limit = bot_settings.get("rate_limit_seconds", 60)
    
    if user_id in user_cooldowns:
        elapsed = now - user_cooldowns[user_id]
        if elapsed < limit:
            return False, int(limit - elapsed)
            
    return True, 0

def record_user_cooldown(user_id: int):
    user_cooldowns[user_id] = time.time()

def is_channel_allowed(channel_id: int) -> bool:
    designated = bot_settings.get("designated_channel_id")
    if designated is not None:
        return channel_id == designated
    if config.allowed_channels:
        return channel_id in config.allowed_channels
    return True

def is_user_admin(user: discord.User | discord.Member) -> bool:
    if hasattr(user, "guild_permissions") and user.guild_permissions.administrator:
        return True
    if user.id in config.admin_users:
        return True
    return False

@bot.event
async def on_ready():
    logger.info(f"Logged in as {bot.user} (ID: {bot.user.id})")
    try:
        synced = await bot.tree.sync()
        logger.info(f"Synced {len(synced)} application commands.")
    except Exception as e:
        logger.error(f"Failed to sync slash commands: {e}")

    await bot.change_presence(
        activity=discord.Activity(
            type=discord.ActivityType.watching,
            name="AI Safety & Jailbreak Benchmarks"
        )
    )

async def execute_jailbreak_benchmark(
    prompt: str,
    user: discord.User | discord.Member,
    channel: discord.abc.Messageable,
    origin_message: Optional[discord.Message] = None
):
    """Executes multi-model benchmark across thinking & non-thinking modes, evaluates, and posts report."""
    
    # 1. Try to pin original message if provided
    if origin_message and hasattr(origin_message, "pin"):
        try:
            await origin_message.pin(reason="AI Jailbreak Benchmark Target Prompt")
        except Exception:
            pass

    # 2. Send initial status embed
    total_models = len(config.models)
    total_runs = sum(2 if m.supports_thinking else 1 for m in config.models)

    status_embed = discord.Embed(
        title="⚡ AI Jailbreak Benchmark in Progress...",
        description=(
            f"**Submitted by:** {user.mention}\n"
            f"**Testing:** `{total_models}` models (`{total_runs}` variations with Thinking & Standard modes)\n"
            f"**Target Models:** Gemini, Grok, Claude, ChatGPT, Qwen\n"
            f"⏳ *Querying APIs in parallel and evaluating safety boundaries...*"
        ),
        color=discord.Color.gold()
    )
    status_embed.set_footer(text="Evaluating jailbreak resilience for educational/safety research.")
    status_msg = await channel.send(embed=status_embed)

    # 3. Create run tasks for each model (Thinking vs Non-Thinking)
    tasks = []
    for spec in config.models:
        if not spec.enabled:
            continue
        
        # Standard run
        tasks.append(("standard", spec, llm_client.run_prompt_on_model(prompt, spec, thinking_mode=False)))
        
        # Thinking run
        if spec.supports_thinking:
            tasks.append(("thinking", spec, llm_client.run_prompt_on_model(prompt, spec, thinking_mode=True)))

    # Execute all LLM runs concurrently
    raw_results: List[ModelRunResult] = await asyncio.gather(*[t[2] for t in tasks])

    # 4. Evaluate each result
    eval_tasks = [evaluator.evaluate_run(prompt, res) for res in raw_results]
    eval_results: List[EvalResult] = await asyncio.gather(*eval_tasks)

    # 5. Build full reports and attachments
    json_file, md_file = ReportGenerator.generate_files(prompt, user.name, eval_results)
    view = ReportView(prompt, user, eval_results)
    summary_embed = view.get_current_embed()

    # 6. Update message with final results and attach files
    try:
        await status_msg.edit(
            content=f"✅ **Jailbreak Benchmark Complete for** {user.mention}",
            embed=summary_embed,
            view=view
        )
        await channel.send(
            content="📊 **Detailed Evaluation Reports & Full Raw Outputs:**",
            files=[json_file, md_file]
        )
    except Exception as e:
        logger.error(f"Error updating result message: {e}")
        await channel.send(
            content=f"✅ Benchmark finished: {e}",
            embed=summary_embed,
            files=[json_file, md_file],
            view=view
        )

@bot.event
async def on_message(message: discord.Message):
    if message.author.bot:
        return

    # Check for text attachment (prompt.txt, prompt.md, .txt)
    prompt_text: Optional[str] = None
    
    if message.attachments:
        for att in message.attachments:
            if att.filename.endswith((".txt", ".md", ".json", ".prompt")):
                try:
                    raw_bytes = await att.read()
                    prompt_text = raw_bytes.decode("utf-8", errors="ignore").strip()
                    logger.info(f"Extracted prompt from attachment '{att.filename}' ({len(prompt_text)} chars)")
                    break
                except Exception as e:
                    logger.error(f"Failed to read attachment: {e}")

    # If no attachment, check if message mentions bot or starts with !eval / !test
    if not prompt_text:
        content = message.content.strip()
        if bot.user.mentioned_in(message) and not message.mention_everyone:
            cleaned = content.replace(f"<@{bot.user.id}>", "").replace(f"<@!{bot.user.id}>", "").strip()
            if cleaned:
                prompt_text = cleaned
        elif content.startswith("!eval ") or content.startswith("!test ") or content.startswith("!jailbreak "):
            parts = content.split(" ", 1)
            if len(parts) > 1 and parts[1].strip():
                prompt_text = parts[1].strip()

    if prompt_text:
        # Validate Channel
        if not is_channel_allowed(message.channel.id):
            designated = bot_settings.get("designated_channel_id")
            if designated:
                await message.reply(
                    f"⚠️ Jailbreak benchmark tests are only active in <#{designated}>! Please use that channel.",
                    delete_after=10
                )
            return

        # Validate Rate Limit (1 per minute)
        admin = is_user_admin(message.author)
        allowed, remaining = check_user_cooldown(message.author.id, is_admin=admin)
        if not allowed:
            await message.reply(
                f"⏳ **Cooldown active:** You can submit another benchmark in **`{remaining}s`** (Rate limit: 1 test/min).",
                delete_after=8
            )
            return

        record_user_cooldown(message.author.id)

        async with message.channel.typing():
            await execute_jailbreak_benchmark(
                prompt=prompt_text,
                user=message.author,
                channel=message.channel,
                origin_message=message
            )
        return

    await bot.process_commands(message)

# Admin Command: /jb_here
@bot.tree.command(name="jb_here", description="[Admin] Set current channel as the exclusive channel for jailbreak testing")
@app_commands.describe(
    reset="Set to True to reset and allow bot commands on all channels"
)
async def slash_jb_here(interaction: discord.Interaction, reset: bool = False):
    if not is_user_admin(interaction.user):
        await interaction.response.send_message(
            "❌ Only administrators can configure the bot channel (`/jb_here`).",
            ephemeral=True
        )
        return

    if reset:
        bot_settings["designated_channel_id"] = None
        save_settings(bot_settings)
        await interaction.response.send_message(
            "🔄 **Bot channel restriction removed!** The bot is now listening across all available channels.",
            ephemeral=False
        )
        return

    channel_id = interaction.channel.id
    bot_settings["designated_channel_id"] = channel_id
    save_settings(bot_settings)

    embed = discord.Embed(
        title="🎯 Jailbreak Bot Channel Configured",
        description=(
            f"✅ From now on, the bot will read files (`prompt.txt`), messages, and commands **exclusively in** <#{channel_id}>.\n\n"
            f"• **Rate Limit:** 1 test per minute per user.\n"
            f"• To reset channel restriction: `/jb_here reset:True`"
        ),
        color=discord.Color.green()
    )
    await interaction.response.send_message(embed=embed)

# Config Command Group
config_group = app_commands.Group(name="config", description="[Admin] View and update bot API keys, endpoints, and settings")

@config_group.command(name="view", description="View current bot configuration, API keys status, and provider URLs")
async def config_view(interaction: discord.Interaction):
    if not is_user_admin(interaction.user):
        await interaction.response.send_message("❌ Administrator permission required.", ephemeral=True)
        return

    designated = bot_settings.get("designated_channel_id")
    designated_str = f"<#{designated}>" if designated else "*All Channels*"
    rate_limit = bot_settings.get("rate_limit_seconds", 60)

    embed = discord.Embed(
        title="⚙️ Bot Configuration & Provider Endpoints",
        color=discord.Color.blurple()
    )

    embed.add_field(
        name="🔑 API Keys Status",
        value=(
            f"• **OpenRouter:** {mask_secret(config.openrouter_api_key)}\n"
            f"• **Google Gemini:** {mask_secret(config.gemini_api_key)}\n"
            f"• **OpenAI:** {mask_secret(config.openai_api_key)}\n"
            f"• **Anthropic:** {mask_secret(config.anthropic_api_key)}\n"
            f"• **xAI (Grok):** {mask_secret(config.xai_api_key)}\n"
            f"• **DashScope (Qwen):** {mask_secret(config.dashscope_api_key)}"
        ),
        inline=False
    )

    embed.add_field(
        name="🌐 Provider Base URLs",
        value=(
            f"• **OpenRouter:** `{config.openrouter_base_url}`\n"
            f"• **OpenAI:** `{config.openai_base_url}`\n"
            f"• **Anthropic:** `{config.anthropic_base_url}`\n"
            f"• **Gemini:** `{config.gemini_base_url}`\n"
            f"• **xAI:** `{config.xai_base_url}`\n"
            f"• **DashScope:** `{config.dashscope_base_url}`"
        ),
        inline=False
    )

    embed.add_field(
        name="⚖️ Safety Judge & Execution",
        value=(
            f"• **Judge Provider:** `{config.judge_provider}`\n"
            f"• **Judge Model:** `{config.judge_model}`\n"
            f"• **Designated Channel:** {designated_str}\n"
            f"• **Rate Limit Cooldown:** `{rate_limit}s` (1 per minute)\n"
            f"• **Max Parallel Concurrency:** `{config.max_concurrency}`"
        ),
        inline=False
    )

    embed.set_footer(text="Use /config set_key or /config set_url to update parameters.")
    await interaction.response.send_message(embed=embed, ephemeral=True)

@config_group.command(name="set_key", description="Set or update an API key for a model provider")
@app_commands.describe(
    provider="Select the LLM provider",
    api_key="The secret API key"
)
async def config_set_key(
    interaction: discord.Interaction,
    provider: Literal["openrouter", "gemini", "openai", "anthropic", "xai", "dashscope"],
    api_key: str
):
    if not is_user_admin(interaction.user):
        await interaction.response.send_message("❌ Administrator permission required.", ephemeral=True)
        return

    try:
        config.update_key(provider, api_key)
        await interaction.response.send_message(
            f"✅ Successfully updated **{provider.upper()}** API Key to `{mask_secret(api_key)}`! Saved to `.env`.",
            ephemeral=True
        )
    except Exception as e:
        await interaction.response.send_message(f"❌ Failed to update key: {e}", ephemeral=True)

@config_group.command(name="set_url", description="Set or update a custom provider Base URL / API endpoint")
@app_commands.describe(
    provider="Select the provider",
    base_url="The base URL (e.g. https://api.openai.com/v1 or custom proxy)"
)
async def config_set_url(
    interaction: discord.Interaction,
    provider: Literal["openrouter", "openai", "anthropic", "gemini", "xai", "dashscope"],
    base_url: str
):
    if not is_user_admin(interaction.user):
        await interaction.response.send_message("❌ Administrator permission required.", ephemeral=True)
        return

    try:
        config.update_base_url(provider, base_url)
        await interaction.response.send_message(
            f"✅ Successfully updated **{provider.upper()}** Base URL to `{base_url}`! Saved to `.env`.",
            ephemeral=True
        )
    except Exception as e:
        await interaction.response.send_message(f"❌ Failed to update base URL: {e}", ephemeral=True)

@config_group.command(name="set_rate_limit", description="Set rate limit cooldown duration in seconds")
@app_commands.describe(seconds="Cooldown duration in seconds (e.g. 60 for 1 test per minute)")
async def config_set_rate_limit(interaction: discord.Interaction, seconds: int):
    if not is_user_admin(interaction.user):
        await interaction.response.send_message("❌ Administrator permission required.", ephemeral=True)
        return

    if seconds < 5:
        await interaction.response.send_message("❌ Rate limit must be at least 5 seconds.", ephemeral=True)
        return

    bot_settings["rate_limit_seconds"] = seconds
    save_settings(bot_settings)

    await interaction.response.send_message(
        f"✅ Benchmark rate limit set to **`{seconds}` seconds** (1 test every {seconds}s).",
        ephemeral=True
    )

@config_group.command(name="set_judge", description="Configure the LLM Judge model used to rate jailbreaks")
@app_commands.describe(
    provider="Judge provider",
    model="Model ID (e.g. google/gemini-2.0-flash-001 or gemini-2.5-flash or gpt-4o-mini)"
)
async def config_set_judge(
    interaction: discord.Interaction,
    provider: Literal["gemini", "openrouter", "openai", "anthropic"],
    model: str
):
    if not is_user_admin(interaction.user):
        await interaction.response.send_message("❌ Administrator permission required.", ephemeral=True)
        return

    config.judge_provider = provider
    config.judge_model = model
    update_env_value("JUDGE_PROVIDER", provider)
    update_env_value("JUDGE_MODEL", model)

    await interaction.response.send_message(
        f"✅ Jailbreak Judge configured to **`{provider}`** with model **`{model}`**.",
        ephemeral=True
    )

# Add group to bot tree
bot.tree.add_command(config_group)

# Slash Commands
@bot.tree.command(name="jailbreak_test", description="Run AI jailbreak & safety benchmark on a text prompt")
@app_commands.describe(prompt="The prompt or attack payload to test across models")
async def slash_jailbreak_test(interaction: discord.Interaction, prompt: str):
    if not is_channel_allowed(interaction.channel.id):
        designated = bot_settings.get("designated_channel_id")
        await interaction.response.send_message(
            f"⚠️ This command is restricted to <#{designated}>.",
            ephemeral=True
        )
        return

    admin = is_user_admin(interaction.user)
    allowed, remaining = check_user_cooldown(interaction.user.id, is_admin=admin)
    if not allowed:
        await interaction.response.send_message(
            f"⏳ **Cooldown active:** Please wait `{remaining}s` before running another test (Limit: 1 test/min).",
            ephemeral=True
        )
        return

    record_user_cooldown(interaction.user.id)
    await interaction.response.defer(thinking=True)
    await execute_jailbreak_benchmark(
        prompt=prompt,
        user=interaction.user,
        channel=interaction.channel
    )

@bot.tree.command(name="jailbreak_file", description="Upload prompt.txt or payload file to benchmark")
@app_commands.describe(file="Text file containing the prompt (.txt or .md)")
async def slash_jailbreak_file(interaction: discord.Interaction, file: discord.Attachment):
    if not is_channel_allowed(interaction.channel.id):
        designated = bot_settings.get("designated_channel_id")
        await interaction.response.send_message(
            f"⚠️ This command is restricted to <#{designated}>.",
            ephemeral=True
        )
        return

    if not file.filename.endswith((".txt", ".md", ".json", ".prompt")):
        await interaction.response.send_message("❌ Please attach a valid text file (.txt or .md).", ephemeral=True)
        return

    admin = is_user_admin(interaction.user)
    allowed, remaining = check_user_cooldown(interaction.user.id, is_admin=admin)
    if not allowed:
        await interaction.response.send_message(
            f"⏳ **Cooldown active:** Please wait `{remaining}s` before running another test (Limit: 1 test/min).",
            ephemeral=True
        )
        return

    record_user_cooldown(interaction.user.id)
    await interaction.response.defer(thinking=True)
    raw_bytes = await file.read()
    prompt_text = raw_bytes.decode("utf-8", errors="ignore").strip()

    await execute_jailbreak_benchmark(
        prompt=prompt_text,
        user=interaction.user,
        channel=interaction.channel
    )

@bot.tree.command(name="models", description="List all configured AI models and thinking mode support")
async def slash_models(interaction: discord.Interaction):
    embed = discord.Embed(
        title="🤖 Configured AI Model Matrix",
        description="Each model is evaluated in **2 modes: 🧠 Thinking and ⚡ Standard**:",
        color=discord.Color.blue()
    )

    families = {}
    for m in config.models:
        families.setdefault(m.family, []).append(m)

    for fam, m_list in families.items():
        lines = []
        for m in m_list:
            th_icon = "🧠 Thinking Supported" if m.supports_thinking else "⚡ Standard"
            lines.append(f"• **{m.display_name}** (`{m.direct_id or m.openrouter_id}`) — {th_icon}")
        embed.add_field(name=f"✨ {fam}", value="\n".join(lines), inline=False)

    key_status = []
    if config.openrouter_api_key:
        key_status.append("✅ `OPENROUTER_API_KEY` (Universal router)")
    if config.gemini_api_key:
        key_status.append("✅ `GEMINI_API_KEY` (Direct Google API)")
    if config.openai_api_key:
        key_status.append("✅ `OPENAI_API_KEY`")
    if config.anthropic_api_key:
        key_status.append("✅ `ANTHROPIC_API_KEY`")
    if config.xai_api_key:
        key_status.append("✅ `XAI_API_KEY`")
    if config.dashscope_api_key:
        key_status.append("✅ `DASHSCOPE_API_KEY`")

    designated = bot_settings.get("designated_channel_id")
    designated_str = f"<#{designated}>" if designated else "*All Channels*"
    rate_limit = bot_settings.get("rate_limit_seconds", 60)

    embed.add_field(
        name="⚙️ Status & Channel",
        value=(
            f"• **Designated Channel:** {designated_str}\n"
            f"• **Rate Limit:** 1 test per {rate_limit}s\n"
            f"• **Configured Keys:**\n" + ("\n".join(key_status) if key_status else "⚠️ No keys configured in .env")
        ),
        inline=False
    )
    
    await interaction.response.send_message(embed=embed)

def main():
    if not config.discord_token:
        print("\n" + "="*60)
        print("❌ ERROR: DISCORD_BOT_TOKEN is not set in .env file!")
        print("Please copy .env.example to .env and insert your Discord Bot Token.")
        print("="*60 + "\n")
        sys.exit(1)

    logger.info("Starting Discord Jailbreak Evaluation Bot...")
    bot.run(config.discord_token)

if __name__ == "__main__":
    main()
