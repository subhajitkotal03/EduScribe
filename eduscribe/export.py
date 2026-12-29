"""Export EduScribe study packs as Markdown, SRT, WebVTT, JSON, and Bengali PDF."""

from __future__ import annotations

import json
from pathlib import Path

from eduscribe.schemas import StudyPack, format_srt_timestamp, format_timestamp


def export_markdown(pack: StudyPack) -> str:
    """Render a structured bilingual Markdown study pack."""
    m = pack.metadata
    lines: list[str] = [
        f"# {m.title} — EduScribe Study Pack",
        "",
        f"- **Duration:** {format_timestamp(m.duration_seconds, include_hours=True)}",
        f"- **Words:** {m.word_count:,}",
        f"- **Chapters:** {m.chapter_count}",
        f"- **Questions:** {m.question_count}",
        f"- **Whisper Model:** `{m.whisper_model}`",
        f"- **Translation Backend:** `{m.translation_backend or 'N/A'}`",
        "",
    ]

    if pack.summary:
        lines.extend(["## Bengali Summary (বাংলা সারসংক্ষেপ)", ""])
        if pack.summary.tldr_bn:
            lines.extend([pack.summary.tldr_bn, ""])
        if pack.summary.bullets_bn:
            for b in pack.summary.bullets_bn:
                lines.append(f"- {b}")
            lines.append("")
        lines.extend(["## English Summary", "", pack.summary.tldr_en, ""])
        if pack.summary.bullets_en:
            for b in pack.summary.bullets_en:
                lines.append(f"- {b}")
            lines.append("")

    if pack.chapters:
        lines.extend(["## Timestamp-Based Notes", ""])
        for c in pack.chapters:
            span = f"[{format_timestamp(c.start)} – {format_timestamp(c.end)}]"
            lines.append(f"### {span} {c.title_en}")
            if c.title_bn:
                lines.append(f"**বাংলা:** {c.title_bn}")
            lines.append("")
            if c.key_terms:
                lines.append(f"**Key Terms:** {', '.join(c.key_terms)}")
                lines.append("")
            if c.summary_bn:
                lines.append(f"**সারাংশ:** {c.summary_bn}")
                lines.append("")
            lines.append(c.summary_en)
            lines.append("")

    if pack.questions:
        lines.extend(["## Important Questions & Answers", ""])
        for i, q in enumerate(pack.questions, start=1):
            ts = format_timestamp(q.timestamp)
            lines.append(f"### Q{i} `[{ts}]` — {q.question_en}")
            if q.question_bn:
                lines.append(f"**প্রশ্ন:** {q.question_bn}")
            lines.append("")
            if q.question_type == "mcq" and q.options_en:
                for oi, opt in enumerate(q.options_en):
                    mark = " *(Correct)*" if oi == q.correct_option_index else ""
                    lines.append(f"- {chr(65 + oi)}. {opt}{mark}")
                lines.append("")
            lines.append(f"**Answer:** {q.answer_en}")
            if q.answer_bn:
                lines.append(f"**উত্তর:** {q.answer_bn}")
            lines.append("")

    if pack.segments:
        lines.extend(["## Full Timestamped Transcript", ""])
        for seg in pack.segments:
            ts = format_timestamp(seg.start)
            lines.append(f"**[{ts}]** {seg.text}")
            if seg.text_bn:
                lines.append(f"> {seg.text_bn}")
        lines.append("")

    return "\n".join(lines)


def export_subtitles(pack: StudyPack, mode: str = "en", vtt: bool = False) -> str:
    """Export SRT or WebVTT subtitles. mode: 'en', 'bn', or 'bilingual'."""
    lines: list[str] = ["WEBVTT", ""] if vtt else []
    for idx, seg in enumerate(pack.segments, start=1):
        start_s = format_srt_timestamp(seg.start, vtt=vtt)
        end_s = format_srt_timestamp(seg.end, vtt=vtt)
        if mode == "bn":
            body = seg.text_bn or seg.text
        elif mode == "bilingual" and seg.text_bn:
            body = f"{seg.text}\n{seg.text_bn}"
        else:
            body = seg.text
        if not vtt:
            lines.append(str(idx))
        lines.append(f"{start_s} --> {end_s}")
        lines.append(body)
        lines.append("")
    return "\n".join(lines)


def export_json(pack: StudyPack) -> str:
    """Serialize StudyPack as formatted UTF-8 JSON."""
    return json.dumps(pack.model_dump(), ensure_ascii=False, indent=2)


def export_pdf_bytes(pack: StudyPack, font_path: Path | None = None) -> bytes:
    """Generate a PDF study pack; uses Noto Sans Bengali TTF if present for Bengali glyphs."""
    from fpdf import FPDF
    from fpdf.enums import XPos, YPos

    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=14)
    pdf.add_page()

    has_bn_font = font_path is not None and font_path.exists()
    if has_bn_font:
        pdf.add_font("NotoBN", "", str(font_path))
        pdf.add_font("NotoBN", "B", str(font_path))
        body_font = "NotoBN"
    else:
        body_font = "Helvetica"

    def safe(text: str) -> str:
        if has_bn_font:
            return text
        return text.encode("latin-1", errors="replace").decode("latin-1")

    def write_line(h: float, txt: str) -> None:
        pdf.set_x(pdf.l_margin)
        pdf.multi_cell(pdf.epw, h, txt, new_x=XPos.LMARGIN, new_y=YPos.NEXT)

    pdf.set_font(body_font, "B", 16)
    write_line(9, safe(f"{pack.metadata.title} - EduScribe Study Pack"))
    pdf.ln(2)
    pdf.set_font(body_font, "", 10)
    write_line(
        6,
        safe(
            f"Duration: {format_timestamp(pack.metadata.duration_seconds, True)} | "
            f"Words: {pack.metadata.word_count} | Chapters: {pack.metadata.chapter_count} | "
            f"Questions: {pack.metadata.question_count}"
        ),
    )
    if not has_bn_font:
        pdf.ln(2)
        pdf.set_text_color(160, 60, 40)
        write_line(
            5,
            "Note: Place NotoSansBengali-Regular.ttf in assets/fonts/ to render Bengali script in PDF.",
        )
        pdf.set_text_color(0, 0, 0)

    if pack.summary:
        pdf.ln(4)
        pdf.set_font(body_font, "B", 13)
        pdf.cell(pdf.epw, 8, "Summary", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        pdf.set_font(body_font, "", 10)
        if has_bn_font and pack.summary.tldr_bn:
            write_line(6, pack.summary.tldr_bn)
            pdf.ln(2)
        write_line(6, safe(pack.summary.tldr_en))

    if pack.chapters:
        pdf.ln(4)
        pdf.set_font(body_font, "B", 13)
        pdf.cell(pdf.epw, 8, "Timestamp-Based Notes", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        for c in pack.chapters:
            pdf.set_font(body_font, "B", 11)
            write_line(6, safe(f"[{format_timestamp(c.start)} - {format_timestamp(c.end)}] {c.title_en}"))
            pdf.set_font(body_font, "", 10)
            if has_bn_font and c.summary_bn:
                write_line(6, c.summary_bn)
            write_line(6, safe(c.summary_en))
            pdf.ln(2)

    if pack.questions:
        pdf.ln(3)
        pdf.set_font(body_font, "B", 13)
        pdf.cell(pdf.epw, 8, "Important Questions & Answers", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        for i, q in enumerate(pack.questions, start=1):
            pdf.set_font(body_font, "B", 10)
            write_line(6, safe(f"Q{i} [{format_timestamp(q.timestamp)}]: {q.question_en}"))
            pdf.set_font(body_font, "", 10)
            if has_bn_font and q.question_bn:
                write_line(6, q.question_bn)
            write_line(6, safe(f"Answer: {q.answer_en}"))
            if has_bn_font and q.answer_bn:
                write_line(6, q.answer_bn)
            pdf.ln(2)

    return bytes(pdf.output())