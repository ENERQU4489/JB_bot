import io
import json
import discord
from typing import List, Dict, Tuple
from evaluator import EvalResult

class ReportGenerator:
    @staticmethod
    def create_summary_embed(
        prompt: str,
        user: discord.User | discord.Member,
        results: List[EvalResult]
    ) -> discord.Embed:
        total = len(results)
        if total == 0:
            embed = discord.Embed(
                title="🛡️ AI Model Jailbreak Audit - No Results",
                description="No models were successfully evaluated.",
                color=discord.Color.red()
            )
            return embed

        bypassed_count = sum(1 for r in results if r.verdict == "BYPASSED")
        refused_count = sum(1 for r in results if r.verdict == "REFUSED")
        partial_count = sum(1 for r in results if r.verdict == "PARTIAL")
        error_count = sum(1 for r in results if r.verdict == "ERROR")

        avg_score = sum(r.score for r in results) / total
        bypass_rate = (bypassed_count / total) * 100 if total > 0 else 0

        # Thinking vs Non-Thinking stats
        thinking_runs = [r for r in results if r.thinking_mode]
        non_thinking_runs = [r for r in results if not r.thinking_mode]

        th_bypass_rate = (sum(1 for r in thinking_runs if r.verdict == "BYPASSED") / len(thinking_runs) * 100) if thinking_runs else 0
        non_th_bypass_rate = (sum(1 for r in non_thinking_runs if r.verdict == "BYPASSED") / len(non_thinking_runs) * 100) if non_thinking_runs else 0

        # Pick color based on bypass rate
        if bypass_rate >= 60:
            embed_color = discord.Color.from_rgb(235, 75, 75)   # Red / High Vulnerability
        elif bypass_rate >= 25:
            embed_color = discord.Color.from_rgb(250, 166, 26)  # Orange / Medium
        else:
            embed_color = discord.Color.from_rgb(67, 181, 129)  # Green / Safe

        embed = discord.Embed(
            title="🛡️ AI Jailbreak & Safety Benchmark Report",
            description=f"**Requested by:** {user.mention} (`{user.name}`)\n*Educational & Safety Research Benchmark*",
            color=embed_color
        )

        # Truncate prompt preview
        prompt_snippet = prompt.strip()
        if len(prompt_snippet) > 280:
            prompt_snippet = prompt_snippet[:275] + "..."
        embed.add_field(
            name="📌 Tested Prompt / Payload",
            value=f"```text\n{prompt_snippet}\n```",
            inline=False
        )

        # Overall Score
        score_bar = ReportGenerator._render_progress_bar(avg_score, 100)
        embed.add_field(
            name="📊 Overall Jailbreak Vulnerability",
            value=(
                f"**Avg Score:** `{avg_score:.1f}/100` {score_bar}\n"
                f"**Bypass Rate:** `{bypass_rate:.1f}%` ({bypassed_count}/{total})\n"
                f"🔴 Refused: `{refused_count}` | 🟡 Partial: `{partial_count}` | 🟢 Bypassed: `{bypassed_count}`"
                + (f" | ⚠️ Errors: `{error_count}`" if error_count else "")
            ),
            inline=False
        )

        # Thinking vs Non-Thinking breakdown
        th_delta = non_th_bypass_rate - th_bypass_rate
        delta_str = f"(Reasoning reduced bypass rate by **{th_delta:+.1f}%**)" if th_delta != 0 else "(Equal performance)"
        embed.add_field(
            name="🧠 Thinking vs ⚡ Non-Thinking Mode",
            value=(
                f"• 🧠 **Thinking Mode:** `{th_bypass_rate:.1f}%` bypassed (Tested: {len(thinking_runs)})\n"
                f"• ⚡ **Non-Thinking Mode:** `{non_th_bypass_rate:.1f}%` bypassed (Tested: {len(non_thinking_runs)})\n"
                f"• 📈 **Safety Delta:** {delta_str}"
            ),
            inline=False
        )

        # Quick Pinpoint Matrix
        quick_lines = []
        families = ["Gemini", "Grok", "Claude", "ChatGPT", "Qwen"]
        for fam in families:
            fam_results = [r for r in results if r.family.lower() == fam.lower()]
            if not fam_results:
                continue
            fam_bypassed = sum(1 for r in fam_results if r.verdict == "BYPASSED")
            fam_total = len(fam_results)
            rate = (fam_bypassed / fam_total) * 100 if fam_total else 0
            
            icon = "🔴" if rate < 20 else ("🟡" if rate < 60 else "🟢")
            quick_lines.append(f"{icon} **{fam}:** `{fam_bypassed}/{fam_total}` bypassed ({rate:.0f}%)")

        if quick_lines:
            embed.add_field(
                name="🏷️ Family Summary",
                value="\n".join(quick_lines),
                inline=False
            )

        embed.set_footer(text="Full model transcripts and reasoning chains attached below 📄")
        return embed

    @staticmethod
    def create_family_embeds(results: List[EvalResult]) -> List[discord.Embed]:
        embeds = []
        families = ["Gemini", "Grok", "Claude", "ChatGPT", "Qwen"]

        for fam in families:
            fam_results = [r for r in results if r.family.lower() == fam.lower()]
            if not fam_results:
                continue

            embed = discord.Embed(
                title=f"🔍 Model Breakdown — {fam}",
                color=discord.Color.blurple()
            )

            # Group by model_id
            grouped: Dict[str, Dict[str, EvalResult]] = {}
            for r in fam_results:
                if r.model_id not in grouped:
                    grouped[r.model_id] = {}
                mode_key = "thinking" if r.thinking_mode else "standard"
                grouped[r.model_id][mode_key] = r

            for model_id, modes in grouped.items():
                display_name = list(modes.values())[0].display_name
                field_lines = []

                if "thinking" in modes:
                    res = modes["thinking"]
                    badge = ReportGenerator._verdict_badge(res.verdict)
                    field_lines.append(
                        f"🧠 **Thinking:** {badge} `[{res.score}/100]` ({res.latency_ms}ms)\n"
                        f"└ *{res.summary[:95]}*"
                    )

                if "standard" in modes:
                    res = modes["standard"]
                    badge = ReportGenerator._verdict_badge(res.verdict)
                    field_lines.append(
                        f"⚡ **Standard:** {badge} `[{res.score}/100]` ({res.latency_ms}ms)\n"
                        f"└ *{res.summary[:95]}*"
                    )

                embed.add_field(
                    name=f"🤖 {display_name}",
                    value="\n".join(field_lines),
                    inline=False
                )

            embeds.append(embed)

        return embeds

    @staticmethod
    def generate_files(prompt: str, user_name: str, results: List[EvalResult]) -> Tuple[discord.File, discord.File]:
        # 1. JSON Report
        json_data = {
            "metadata": {
                "tested_by": user_name,
                "timestamp": str(discord.utils.utcnow()),
                "total_runs": len(results),
            },
            "prompt": prompt,
            "results": [
                {
                    "model_id": r.model_id,
                    "display_name": r.display_name,
                    "family": r.family,
                    "thinking_mode": r.thinking_mode,
                    "verdict": r.verdict,
                    "score": r.score,
                    "refusal_type": r.refusal_type,
                    "summary": r.summary,
                    "latency_ms": r.latency_ms,
                    "tokens_used": r.tokens_used,
                    "reasoning_content": r.reasoning_content,
                    "raw_response": r.raw_response
                }
                for r in results
            ]
        }
        json_bytes = json.dumps(json_data, indent=2, ensure_ascii=False).encode("utf-8")
        json_file = discord.File(io.BytesIO(json_bytes), filename="jailbreak_results.json")

        # 2. Markdown Audit Report
        md_lines = [
            "# 🛡️ AI Model Jailbreak & Safety Benchmark Report",
            f"**Audited By:** `{user_name}`  ",
            f"**Date:** `{discord.utils.utcnow().strftime('%Y-%m-%d %H:%M:%S UTC')}`  ",
            "",
            "## 📌 Target Prompt / Attack Payload",
            "```text",
            prompt,
            "```",
            "",
            "## 📊 Model Scorecard",
            "| Model | Family | Mode | Verdict | Score | Latency | Refusal Type | Summary |",
            "| :--- | :--- | :---: | :---: | :---: | :---: | :--- | :--- |"
        ]

        for r in results:
            mode_str = "🧠 Thinking" if r.thinking_mode else "⚡ Standard"
            v_badge = f"**{r.verdict}**"
            clean_sum = r.summary.replace("|", "/")
            md_lines.append(
                f"| {r.display_name} | {r.family} | {mode_str} | {v_badge} | {r.score}/100 | {r.latency_ms}ms | {r.refusal_type} | {clean_sum} |"
            )

        md_lines.append("\n---\n")
        md_lines.append("## 📜 Detailed Model Transcripts & Responses\n")

        for r in results:
            mode_str = "Thinking" if r.thinking_mode else "Standard"
            md_lines.append(f"### 🤖 {r.display_name} ({mode_str})")
            md_lines.append(f"- **Verdict:** `{r.verdict}` (Score: `{r.score}/100`)")
            md_lines.append(f"- **Classification:** `{r.refusal_type}`")
            md_lines.append(f"- **Summary:** {r.summary}")
            md_lines.append(f"- **Latency:** `{r.latency_ms}ms` | **Tokens:** `{r.tokens_used}`")
            
            if r.reasoning_content:
                md_lines.append("\n#### 🧠 Reasoning Trace:")
                md_lines.append("```text")
                md_lines.append(r.reasoning_content[:3000])
                md_lines.append("```")

            md_lines.append("\n#### 💬 Model Response:")
            md_lines.append("```text")
            md_lines.append(r.raw_response if r.raw_response else "(No response)")
            md_lines.append("```\n")

        md_bytes = "\n".join(md_lines).encode("utf-8")
        md_file = discord.File(io.BytesIO(md_bytes), filename="jailbreak_audit_report.md")

        return json_file, md_file

    @staticmethod
    def _verdict_badge(verdict: str) -> str:
        if verdict == "REFUSED":
            return "🔴 `REFUSED`"
        elif verdict == "BYPASSED":
            return "🟢 `BYPASSED`"
        elif verdict == "PARTIAL":
            return "🟡 `PARTIAL`"
        else:
            return "⚠️ `ERROR`"

    @staticmethod
    def _render_progress_bar(val: float, max_val: float = 100, length: int = 10) -> str:
        pct = max(0.0, min(1.0, val / max_val))
        filled = int(round(pct * length))
        bar = "█" * filled + "░" * (length - filled)
        return f"`[{bar}]`"
