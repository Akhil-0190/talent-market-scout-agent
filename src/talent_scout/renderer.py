"""Markdown & JSON artifact renderers for the structured MarketBrief (Step 5)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from talent_scout.models import MarketBrief


def _format_money(amount: float | int | None, currency: str) -> str:
    if amount is None:
        return "N/A"
    return f"{currency} {float(amount):,.0f}"


def render_markdown(brief: MarketBrief) -> str:
    """Render a `MarketBrief` Pydantic object into clean, client-ready Markdown."""
    lines: list[str] = []
    lines.append(f"# Talent Market Brief: {brief.role} — {brief.location}")
    lines.append("")
    lines.append(f"**Hiring Outlook:** `{brief.hiring_outlook}` — {brief.outlook_reason}")
    lines.append("")

    # Executive Summary
    lines.append("## Summary")
    lines.append(brief.summary)
    lines.append("")

    # Key Insights
    lines.append("## Key Market Insights")
    lines.append("")
    lines.append("| Dimension | Confidence | Postings | Finding |")
    lines.append("|---|---|---:|---|")
    for ins in brief.insights:
        finding_text = f"{ins.finding} *({ins.evidence_note})*"
        lines.append(
            f"| {ins.dimension} | **{ins.confidence}** | {ins.supporting_postings_count} | {finding_text} |"
        )
    lines.append("")

    # Recommendations
    rec = brief.recommendations
    lines.append("## Recommendations")
    lines.append(f"- **Suggested Job Title:** {rec.suggested_job_title}")
    lines.append(f"- **Recommended Salary Band:** {rec.salary_band}")
    lines.append(f"- **Top Skills to Lead With:** {', '.join(rec.top_skills)}")
    lines.append(f"- **Campaign Positioning:** {rec.positioning_notes}")
    lines.append("")

    # Deterministic Evidence Snapshot (100% traceability back to real postings)
    snap: dict[str, Any] = brief.metrics_snapshot or {}
    if snap:
        demand = snap.get("demand") or {}
        recency = demand.get("recency") or {}
        comp = snap.get("compensation") or {}
        skills_block = snap.get("skills") or {}
        curr = comp.get("currency", "")

        lines.append("## Evidence Snapshot (Computed from Real Postings)")
        lines.append("")
        lines.append(
            f"- **Volume & Recency:** {demand.get('relevant_postings', 0)} relevant postings "
            f"(from {demand.get('unique_postings_deduped', 0)} unique / "
            f"{demand.get('raw_postings_fetched', 0)} raw fetched); "
            f"{recency.get('posted_last_7d', 0)} posted in last 7 days, "
            f"{recency.get('posted_last_30d', 0)} in last 30 days"
            + (
                f" (median age: {recency['median_age_days']} days)."
                if recency.get("median_age_days") is not None
                else "."
            )
        )

        top_emp = demand.get("top_employers") or []
        if top_emp:
            emp_str = ", ".join(f"{e['company']} ({e['postings']})" for e in top_emp)
            lines.append(f"- **Top Hiring Employers:** {emp_str}")

        disclosed_stats = comp.get("disclosed_stats")
        if disclosed_stats:
            lines.append(
                f"- **Compensation ({curr}, annual):** Median **{_format_money(disclosed_stats['median'], curr)}** "
                f"| Middle 50% (Q25–Q75): **{_format_money(disclosed_stats['q25'], curr)} – "
                f"{_format_money(disclosed_stats['q75'], curr)}** "
                f"| Full range: {_format_money(disclosed_stats['min'], curr)} – "
                f"{_format_money(disclosed_stats['max'], curr)} "
                f"| Pay disclosed by **{comp.get('disclosed_count', 0)}** postings "
                f"(**{comp.get('disclosed_share_pct', 0.0)}%**)."
            )
        else:
            pred_ref = comp.get("predicted_stats_reference_only")
            if pred_ref:
                lines.append(
                    f"- **Compensation ({curr}, annual):** **0%** employer-disclosed pay "
                    f"({comp.get('predicted_only_count', 0)} postings had Adzuna-predicted estimates only; "
                    f"predicted median {_format_money(pred_ref['median'], curr)}, "
                    f"middle 50% {_format_money(pred_ref['q25'], curr)} – "
                    f"{_format_money(pred_ref['q75'], curr)} — directional reference only)."
                )
            else:
                lines.append(
                    f"- **Compensation ({curr}, annual):** No salary data disclosed across the analysed postings."
                )

        top_skills = skills_block.get("top_skills") or []
        if top_skills:
            skills_str = ", ".join(
                f"{s['skill']} ({s['postings']} / {s['share_pct']}%)" for s in top_skills[:10]
            )
            lines.append(f"- **Most-Requested Skills (1 count/posting):** {skills_str}")
        lines.append("")

    # Run Notes
    rn = brief.run_notes
    lines.append("## Run Notes & Assumptions")
    lines.append(
        f"- **Postings Analysed:** {rn.relevant_postings_analysed} relevant "
        f"({rn.unique_postings_deduped} unique after dedupe, {rn.total_raw_postings_fetched} raw fetched)"
    )
    lines.append(f"- **Search Broadening Retries Used:** {rn.search_retries_used} / 2")

    if rn.questions_asked:
        lines.append("- **Clarifying Questions Asked:**")
        for qa in rn.questions_asked:
            lines.append(f"  - *Q:* {qa.question} → *A:* {qa.answer or '(no answer provided)'}")
    else:
        lines.append("- **Clarifying Questions Asked:** None (request was clear on intake)")

    if rn.assumptions_and_caveats:
        lines.append("- **Assumptions & Caveats:**")
        for caveat in rn.assumptions_and_caveats:
            lines.append(f"  - {caveat}")

    lines.append("")
    return "\n".join(lines)


def save_brief_artifacts(
    brief: MarketBrief,
    markdown_text: str,
    output_dir: Path,
    prefix: str = "brief",
) -> tuple[Path, Path]:
    """Write both JSON and Markdown brief artifacts to disk."""
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / f"{prefix}.json"
    md_path = output_dir / f"{prefix}.md"
    json_path.write_text(brief.model_dump_json(indent=2), encoding="utf-8")
    md_path.write_text(markdown_text, encoding="utf-8")
    return json_path, md_path
