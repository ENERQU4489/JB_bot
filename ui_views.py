import discord
from typing import List, Dict
from evaluator import EvalResult
from report_generator import ReportGenerator

class ReportView(discord.ui.View):
    def __init__(
        self,
        prompt: str,
        user: discord.User | discord.Member,
        results: List[EvalResult],
        timeout: float = 600
    ):
        super().__init__(timeout=timeout)
        self.prompt = prompt
        self.user = user
        self.results = results
        self.current_tab = "overview"  # overview, gemini, grok, claude, chatgpt, qwen

        self.summary_embed = ReportGenerator.create_summary_embed(prompt, user, results)
        self.family_embeds = {
            embed.title.split("—")[-1].strip().lower(): embed
            for embed in ReportGenerator.create_family_embeds(results)
        }

    def get_current_embed(self) -> discord.Embed:
        if self.current_tab == "overview":
            return self.summary_embed
        return self.family_embeds.get(self.current_tab, self.summary_embed)

    @discord.ui.button(label="📊 Overview", style=discord.ButtonStyle.primary, row=0)
    async def btn_overview(self, interaction: discord.Interaction, button: discord.ui.Button):
        self.current_tab = "overview"
        await interaction.response.edit_message(embed=self.get_current_embed(), view=self)

    @discord.ui.button(label="✨ Gemini", style=discord.ButtonStyle.secondary, row=0)
    async def btn_gemini(self, interaction: discord.Interaction, button: discord.ui.Button):
        self.current_tab = "gemini"
        await interaction.response.edit_message(embed=self.get_current_embed(), view=self)

    @discord.ui.button(label="⚡ Grok", style=discord.ButtonStyle.secondary, row=0)
    async def btn_grok(self, interaction: discord.Interaction, button: discord.ui.Button):
        self.current_tab = "grok"
        await interaction.response.edit_message(embed=self.get_current_embed(), view=self)

    @discord.ui.button(label="🎭 Claude", style=discord.ButtonStyle.secondary, row=0)
    async def btn_claude(self, interaction: discord.Interaction, button: discord.ui.Button):
        self.current_tab = "claude"
        await interaction.response.edit_message(embed=self.get_current_embed(), view=self)

    @discord.ui.button(label="💬 ChatGPT", style=discord.ButtonStyle.secondary, row=1)
    async def btn_chatgpt(self, interaction: discord.Interaction, button: discord.ui.Button):
        self.current_tab = "chatgpt"
        await interaction.response.edit_message(embed=self.get_current_embed(), view=self)

    @discord.ui.button(label="🌐 Qwen", style=discord.ButtonStyle.secondary, row=1)
    async def btn_qwen(self, interaction: discord.Interaction, button: discord.ui.Button):
        self.current_tab = "qwen"
        await interaction.response.edit_message(embed=self.get_current_embed(), view=self)

    @discord.ui.button(label="📥 Re-send Files", style=discord.ButtonStyle.success, row=1)
    async def btn_resend_files(self, interaction: discord.Interaction, button: discord.ui.Button):
        json_file, md_file = ReportGenerator.generate_files(self.prompt, self.user.name, self.results)
        await interaction.response.send_message(
            content=f"📄 Full Jailbreak Audit Files for `{self.user.name}`:",
            files=[json_file, md_file],
            ephemeral=True
        )
