"""
End of meeting summarization.

When a session ends, this reads the full labeled transcript out of memory, asks
the model for a structured summary, and writes two files: a markdown file (summary
plus full transcript) and a Word .docx of the same, so the summary can be
downloaded and shared. It reuses the same Gemini chat model the rest of the app
uses, so there is no new key.

It only reads the transcript memory at shutdown. It does not touch capture,
retrieval, or the query loop.
"""

import os
import time

from docrag.config import CHAT_MODEL, get_client

# meetings/ sits at the project root, next to the meeting package.
MEETINGS_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "meetings"
)

# Below this many real spoken words, treat the meeting as too short to summarize
# rather than asking the model to invent something from almost nothing.
MIN_WORDS = 12

SUMMARY_INSTRUCTION = (
    "You are an expert meeting summarizer. You are given a raw transcript of a "
    "live meeting. Each line is tagged [ME] for the user and [THEM] for other "
    "participants, with a timestamp. The transcript is rough: it may contain "
    "speech to text errors, repeated or half finished lines, and echo where the "
    "same words appear under both [ME] and [THEM]. Treat obvious duplicates as a "
    "single statement, and read past small transcription errors.\n\n"
    "Write a clear, well organized, genuinely useful summary using ONLY what the "
    "transcript supports. Do not invent anything that was not said, and do not "
    "use outside knowledge. Use exactly these sections, each heading on its own "
    "line, in this order:\n\n"
    "Title:\n"
    "A short, specific title for this meeting, on one line.\n\n"
    "Summary:\n"
    "A substantive paragraph of 3 to 6 sentences explaining what the meeting was "
    "about, the main line of discussion, and how it developed.\n\n"
    "Key points:\n"
    "The main points and topics discussed, as a bullet list where each line starts "
    'with "- ". Capture real substance, not filler or greetings.\n\n'
    "Decisions:\n"
    'Decisions that were actually made, as "- " bullets. If none, write "- None".\n\n'
    "Action items:\n"
    'Tasks people committed to, as "- " bullets. After each item put the owner in '
    "parentheses: use the speaker when clear, for example (ME) or (THEM), a named "
    "person if the transcript names one, or (owner unspecified) if unclear. If "
    'there are none, write "- None".\n\n'
    "Open questions:\n"
    'Questions raised but left unresolved, as "- " bullets. If none, write '
    '"- None".\n\n'
    "Ground everything strictly in the transcript. Do not use em dashes anywhere, "
    "use commas or periods instead."
)

# Section headers the docx builder recognises so it can style them as headings.
_SECTION_HEADERS = {
    "title:", "summary:", "key points:", "decisions:", "action items:",
    "open questions:", "recap:", "key decisions:",
}

# Built from code points (0x2014 em dash, 0x2013 en dash) so this source file
# itself contains no dash characters.
_EM_DASH = chr(0x2014)
_EN_DASH = chr(0x2013)


def _strip_dashes(text):
    """Replace em and en dashes so the saved files never contain them."""
    return text.replace(_EM_DASH, " - ").replace(_EN_DASH, "-")


def generate_summary(transcript_text):
    """Ask the model for the structured summary, grounded in the transcript."""
    prompt = (
        f"{SUMMARY_INSTRUCTION}\n\n"
        f"Transcript:\n{transcript_text}\n\n"
        "Summary:"
    )
    client = get_client()
    resp = client.models.generate_content(model=CHAT_MODEL, contents=prompt)
    return (resp.text or "").strip() or "The model returned an empty summary."


def _file_content(readable_time, summary, transcript):
    return (
        "# Meeting summary\n\n"
        f"Saved: {readable_time}\n\n"
        f"{summary}\n\n"
        "## Full transcript\n\n"
        f"{transcript or '(no transcript was captured)'}\n"
    )


def build_docx(readable_time, summary, transcript, out_path):
    """
    Write the summary and transcript to a Word .docx.

    We parse the summary text simply: a known section header (or any short line
    ending in a colon) becomes a heading, a line starting with "- " becomes a
    bullet, everything else becomes a paragraph. The full transcript follows under
    its own heading.
    """
    from docx import Document

    doc = Document()
    doc.add_heading("Meeting Summary", level=0)
    doc.add_paragraph(f"Saved: {readable_time}")

    for raw in summary.split("\n"):
        line = raw.strip()
        if not line:
            continue
        low = line.lower()
        if low in _SECTION_HEADERS or (line.endswith(":") and len(line) < 40):
            doc.add_heading(line.rstrip(":"), level=1)
        elif line.startswith("- ") or line.startswith("* "):
            doc.add_paragraph(line[2:], style="List Bullet")
        else:
            doc.add_paragraph(line)

    doc.add_heading("Full Transcript", level=1)
    for raw in (transcript or "(no transcript was captured)").split("\n"):
        if raw.strip():
            doc.add_paragraph(raw)

    doc.save(out_path)


def save_meeting(memory, meetings_dir=MEETINGS_DIR):
    """
    Summarize the transcript in memory and save it as markdown and .docx. Returns
    the markdown file path (the .docx is at the same name with a .docx extension).

    Always writes a file, even on an empty or failed run, so a meeting is never
    lost.
    """
    os.makedirs(meetings_dir, exist_ok=True)

    lines = memory.lines()
    transcript = memory.render()
    real_words = sum(len(row["text"].split()) for row in lines)

    if real_words < MIN_WORDS:
        summary = (
            "Meeting too short or empty to summarize. No decisions or action "
            "items were captured."
        )
    else:
        try:
            summary = generate_summary(transcript)
        except Exception as e:  # noqa: BLE001  never lose the transcript over an API error
            summary = (
                "Summary could not be generated (" + str(e)[:120] + "). "
                "The full transcript is preserved below."
            )

    summary = _strip_dashes(summary)
    transcript = _strip_dashes(transcript)

    stamp = time.strftime("%Y%m%d_%H%M%S")
    readable = time.strftime("%Y-%m-%d %H:%M:%S")
    md_path = os.path.join(meetings_dir, f"meeting_{stamp}.md")
    docx_path = os.path.join(meetings_dir, f"meeting_{stamp}.docx")

    with open(md_path, "w", encoding="utf-8") as f:
        f.write(_file_content(readable, summary, transcript))

    # The .docx is a nice to have. If python-docx is missing or errors, we still
    # keep the markdown, so a meeting is never lost over a formatting problem.
    try:
        build_docx(readable, summary, transcript, docx_path)
    except Exception as e:  # noqa: BLE001
        print("note: could not write the .docx summary:", e)

    return md_path
