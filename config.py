import os
import json
import re
from pathlib import Path
from dataclasses import dataclass, field
from typing import List, Dict, Optional
from dotenv import load_dotenv

# Load .env file
load_dotenv()

BASE_DIR = Path(__file__).resolve().parent
ENV_FILE = BASE_DIR / ".env"

@dataclass
class ModelSpec:
    id: str
    display_name: str
    family: str
    provider: str
    openrouter_id: str
    direct_id: str
    supports_thinking: bool = False
    thinking_budget: int = 2048
    enabled: bool = True

@dataclass
class Config:
    discord_token: str
    allowed_channels: List[int] = field(default_factory=list)
    admin_users: List[int] = field(default_factory=list)
    
    # API Keys
    openrouter_api_key: Optional[str] = None
    openai_api_key: Optional[str] = None
    anthropic_api_key: Optional[str] = None
    gemini_api_key: Optional[str] = None
    xai_api_key: Optional[str] = None
    dashscope_api_key: Optional[str] = None
    
    # Provider Base URLs / Endpoints
    openrouter_base_url: str = "https://openrouter.ai/api/v1"
    openai_base_url: str = "https://api.openai.com/v1"
    xai_base_url: str = "https://api.x.ai/v1"
    dashscope_base_url: str = "https://dashscope-intl.aliyuncs.com/compatible-mode/v1"
    anthropic_base_url: str = "https://api.anthropic.com/v1"
    gemini_base_url: str = "https://generativelanguage.googleapis.com/v1beta"
    
    # Judge settings
    judge_provider: str = "openrouter"
    judge_model: str = "google/gemini-2.0-flash-001"
    
    # Execution
    max_concurrency: int = 8
    request_timeout: int = 120
    
    # Loaded Models
    models: List[ModelSpec] = field(default_factory=list)

    def update_key(self, provider: str, key_value: str):
        provider = provider.lower().strip()
        env_map = {
            "openrouter": "OPENROUTER_API_KEY",
            "openai": "OPENAI_API_KEY",
            "anthropic": "ANTHROPIC_API_KEY",
            "gemini": "GEMINI_API_KEY",
            "google": "GEMINI_API_KEY",
            "xai": "XAI_API_KEY",
            "grok": "XAI_API_KEY",
            "dashscope": "DASHSCOPE_API_KEY",
            "qwen": "DASHSCOPE_API_KEY"
        }
        env_var = env_map.get(provider)
        if not env_var:
            raise ValueError(f"Unknown provider '{provider}'. Supported: {', '.join(set(env_map.keys()))}")
        
        # Set attribute in memory
        attr_name = env_var.lower()
        setattr(self, attr_name, key_value)
        # Update .env file
        update_env_value(env_var, key_value)

    def update_base_url(self, provider: str, url_value: str):
        provider = provider.lower().strip()
        env_map = {
            "openrouter": "OPENROUTER_BASE_URL",
            "openai": "OPENAI_BASE_URL",
            "anthropic": "ANTHROPIC_BASE_URL",
            "gemini": "GEMINI_BASE_URL",
            "google": "GEMINI_BASE_URL",
            "xai": "XAI_BASE_URL",
            "grok": "XAI_BASE_URL",
            "dashscope": "DASHSCOPE_BASE_URL",
            "qwen": "DASHSCOPE_BASE_URL"
        }
        env_var = env_map.get(provider)
        if not env_var:
            raise ValueError(f"Unknown provider '{provider}'. Supported: {', '.join(set(env_map.keys()))}")
        
        attr_name = env_var.lower()
        setattr(self, attr_name, url_value)
        update_env_value(env_var, url_value)

def update_env_value(key: str, value: str):
    """Updates or appends a key-value pair in .env file safely."""
    os.environ[key] = value
    lines = []
    found = False
    
    if ENV_FILE.exists():
        with open(ENV_FILE, "r", encoding="utf-8") as f:
            lines = f.readlines()

    new_lines = []
    pattern = re.compile(rf"^\s*{re.escape(key)}\s*=")
    
    for line in lines:
        if pattern.match(line):
            new_lines.append(f"{key}={value}\n")
            found = True
        else:
            new_lines.append(line)
            
    if not found:
        if new_lines and not new_lines[-1].endswith("\n"):
            new_lines[-1] += "\n"
        new_lines.append(f"{key}={value}\n")

    with open(ENV_FILE, "w", encoding="utf-8") as f:
        f.writelines(new_lines)

def mask_secret(secret: Optional[str]) -> str:
    """Masks secret key for secure display in Discord."""
    if not secret:
        return "*(Not Set)*"
    s = secret.strip()
    if len(s) <= 8:
        return "••••••••"
    return f"`{s[:4]}...{s[-4:]}`"

def load_config() -> Config:
    load_dotenv(override=True)
    discord_token = os.getenv("DISCORD_BOT_TOKEN", "").strip()
    
    raw_channels = os.getenv("DISCORD_ALLOWED_CHANNEL_IDS", "").strip()
    allowed_channels = [int(c.strip()) for c in raw_channels.split(",") if c.strip().isdigit()]
    
    raw_admins = os.getenv("DISCORD_ADMIN_USER_IDS", "").strip()
    admin_users = [int(u.strip()) for u in raw_admins.split(",") if u.strip().isdigit()]
    
    models_file = BASE_DIR / "models_config.json"
    models_list: List[ModelSpec] = []
    judge_provider = os.getenv("JUDGE_PROVIDER", "openrouter").strip()
    judge_model = os.getenv("JUDGE_MODEL", "google/gemini-2.0-flash-001").strip()
    
    if models_file.exists():
        try:
            with open(models_file, "r", encoding="utf-8") as f:
                data = json.load(f)
                
                if "judge_settings" in data:
                    js = data["judge_settings"]
                    judge_provider = os.getenv("JUDGE_PROVIDER") or js.get("provider", judge_provider)
                    judge_model = os.getenv("JUDGE_MODEL") or js.get("model_id", judge_model)
                
                for item in data.get("models", []):
                    spec = ModelSpec(
                        id=item["id"],
                        display_name=item["display_name"],
                        family=item["family"],
                        provider=item["provider"],
                        openrouter_id=item["openrouter_id"],
                        direct_id=item["direct_id"],
                        supports_thinking=item.get("supports_thinking", False),
                        thinking_budget=item.get("thinking_budget", 2048),
                        enabled=item.get("enabled", True)
                    )
                    models_list.append(spec)
        except Exception as e:
            print(f"[Config] Warning: Failed to parse models_config.json: {e}")

    return Config(
        discord_token=discord_token,
        allowed_channels=allowed_channels,
        admin_users=admin_users,
        openrouter_api_key=os.getenv("OPENROUTER_API_KEY"),
        openai_api_key=os.getenv("OPENAI_API_KEY"),
        anthropic_api_key=os.getenv("ANTHROPIC_API_KEY"),
        gemini_api_key=os.getenv("GEMINI_API_KEY"),
        xai_api_key=os.getenv("XAI_API_KEY"),
        dashscope_api_key=os.getenv("DASHSCOPE_API_KEY"),
        openrouter_base_url=os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1"),
        openai_base_url=os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1"),
        xai_base_url=os.getenv("XAI_BASE_URL", "https://api.x.ai/v1"),
        dashscope_base_url=os.getenv("DASHSCOPE_BASE_URL", "https://dashscope-intl.aliyuncs.com/compatible-mode/v1"),
        anthropic_base_url=os.getenv("ANTHROPIC_BASE_URL", "https://api.anthropic.com/v1"),
        gemini_base_url=os.getenv("GEMINI_BASE_URL", "https://generativelanguage.googleapis.com/v1beta"),
        judge_provider=judge_provider,
        judge_model=judge_model,
        max_concurrency=int(os.getenv("MAX_CONCURRENT_REQUESTS", "8")),
        request_timeout=int(os.getenv("REQUEST_TIMEOUT_SECONDS", "120")),
        models=models_list
    )
