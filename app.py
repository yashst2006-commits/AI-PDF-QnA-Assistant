import math
import os
import re
from datetime import datetime
from html import escape
from io import BytesIO
from pathlib import Path

import google.generativeai as genai
import streamlit as st
from dotenv import load_dotenv
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer

from utils.embeddings import get_embedding
from utils.pdf_reader import extract_pages, split_pages
from utils.vector_store import VectorStore


GEMINI_MODEL = "gemini-2.5-flash"
QUOTA_ERROR_MESSAGE = "Gemini API quota exceeded. Please try again later."
GENERIC_ERROR_MESSAGE = "Unable to get a response from Gemini. Please try again."
SUMMARY_LANGUAGES = ["English", "Tamil", "Hindi", "Telugu", "Kannada"]

load_dotenv()

st.set_page_config(
    page_title="AI PDF Assistant",
    page_icon="📄",
    layout="centered",
)

api_key = os.getenv("GOOGLE_API_KEY")

if not api_key:
    try:
        api_key = st.secrets["GOOGLE_API_KEY"]
    except (KeyError, FileNotFoundError):
        api_key = None
    except Exception:
        api_key = None

if not api_key:
    st.error(
        "Google Gemini API key is missing. Add GOOGLE_API_KEY to your local "
        ".env file or Streamlit Community Cloud Secrets."
    )
    st.stop()

genai.configure(api_key=api_key)


def friendly_gemini_error(error: Exception) -> str:
    """Return a user-friendly message for Gemini API failures."""
    error_text = str(error).lower()
    quota_indicators = ("quota", "429", "resource exhausted", "resourceexhausted")

    if any(indicator in error_text for indicator in quota_indicators):
        return QUOTA_ERROR_MESSAGE

    return GENERIC_ERROR_MESSAGE


def generate_gemini_content(prompt: str) -> str:
    """Send a prompt to Gemini and return its text safely to the caller."""
    try:
        model = genai.GenerativeModel(GEMINI_MODEL)
        response = model.generate_content(prompt)
        return response.text
    except Exception:
        raise


def generate_document_summary(document_text: str, language: str) -> str:
    """Generate a structured summary in the selected language."""
    prompt = f"""You are an expert document analyst.

Generate a concise summary of this document in {language}.

The summary should include:
- Overview
- Important Points
- Conclusion

Write the complete response, including section headings, in {language}. Use
only information present in the document. Keep the tone professional, use
clear bullet points where helpful, and do not add outside knowledge.

Document:
{document_text}
"""
    return generate_gemini_content(prompt)


def generate_suggested_questions(document_text: str) -> list[str]:
    """Generate five useful questions grounded in the uploaded document."""
    prompt = f"""You are an intelligent PDF assistant.

Read the document below and generate exactly five useful, specific questions
that a reader could ask about its most important content. Every question must
be answerable from the document. Return only the five questions, one per line,
with no heading or explanation.

Document:
{document_text}
"""
    response_text = generate_gemini_content(prompt)
    questions = []

    for line in response_text.splitlines():
        question = re.sub(r"^\s*(?:[-*•]|\d+[.)])\s*", "", line).strip()
        question = question.strip('"\'')

        if question:
            questions.append(question)

    return questions[:5]


def get_chunk_text(chunk) -> str:
    """Read text from new page-aware chunks or legacy string chunks."""
    return chunk["text"] if isinstance(chunk, dict) else chunk


def calculate_document_statistics(pages: list, chunks: list) -> dict:
    """Calculate document statistics from extracted pages and chunks."""
    total_words = sum(len(page["text"].split()) for page in pages)
    total_characters = sum(len(page["text"]) for page in pages)
    reading_time = math.ceil(total_words / 200) if total_words else 0

    return {
        "pages": len(pages),
        "words": total_words,
        "characters": total_characters,
        "chunks": len(chunks),
        "reading_time": reading_time,
    }


def get_source_pages(chunks: list) -> list[int]:
    """Return sorted, unique page numbers from retrieved chunks."""
    return sorted(
        {
            chunk["page"]
            for chunk in chunks
            if isinstance(chunk, dict) and chunk.get("page") is not None
        }
    )


def show_retrieved_context(chunks: list) -> None:
    """Render the source chunks used for an answer."""
    if not chunks:
        return

    with st.expander("🔍 Retrieved Context"):
        for number, chunk in enumerate(chunks, start=1):
            page = chunk.get("page") if isinstance(chunk, dict) else None
            chunk_title = f"**Chunk {number}**"

            if page is not None:
                chunk_title += f" · Page {page}"

            st.markdown(chunk_title)
            st.text(get_chunk_text(chunk))

            if number < len(chunks):
                st.divider()


def show_source_pages(chunks: list) -> None:
    """Display unique page citations for retrieved chunks."""
    pages = get_source_pages(chunks)

    if not pages:
        return

    with st.expander("📄 Source Pages"):
        st.markdown("**📄 Sources**")
        st.markdown(" ".join(f"`Page {page}`" for page in pages))


def render_answer(answer: str) -> None:
    """Render API failures as errors and successful answers as Markdown."""
    if answer in (QUOTA_ERROR_MESSAGE, GENERIC_ERROR_MESSAGE):
        st.error(answer)
    else:
        st.markdown(answer)


def register_report_font() -> str:
    """Register an available Unicode font for multilingual PDF reports."""
    font_name = "PDFReportUnicode"

    if font_name in pdfmetrics.getRegisteredFontNames():
        return font_name

    font_candidates = (
        Path("C:/Windows/Fonts/Nirmala.ttc"),
        Path("C:/Windows/Fonts/Nirmala.ttf"),
        Path("/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf"),
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
    )

    for font_path in font_candidates:
        if not font_path.exists():
            continue

        try:
            if font_path.suffix.lower() == ".ttc":
                font = TTFont(font_name, str(font_path), subfontIndex=0)
            else:
                font = TTFont(font_name, str(font_path))

            pdfmetrics.registerFont(font)
            return font_name
        except Exception:
            continue

    return "Helvetica"


def format_report_text(text: str) -> str:
    """Convert lightweight Markdown into safe ReportLab paragraph text."""
    clean_text = re.sub(r"(?m)^#{1,6}\s*", "", text or "")
    clean_text = clean_text.replace("**", "").replace("__", "")
    clean_text = clean_text.replace("`", "")
    clean_text = re.sub(r"[\x00-\x08\x0B\x0C\x0E-\x1F]", "", clean_text)
    return escape(clean_text).replace("\n", "<br/>")


def build_pdf_report(
    chat_history: list,
    summary: str,
    summary_language: str,
    context_history: list,
) -> bytes:
    """Build an in-memory PDF containing the summary, chat, and sources."""
    buffer = BytesIO()
    font_name = register_report_font()
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "ReportTitle",
        parent=styles["Title"],
        fontName=font_name,
        alignment=TA_CENTER,
        spaceAfter=18,
    )
    heading_style = ParagraphStyle(
        "ReportHeading",
        parent=styles["Heading2"],
        fontName=font_name,
        spaceBefore=12,
        spaceAfter=8,
    )
    body_style = ParagraphStyle(
        "ReportBody",
        parent=styles["BodyText"],
        fontName=font_name,
        leading=15,
        spaceAfter=8,
    )
    question_style = ParagraphStyle(
        "ReportQuestion",
        parent=body_style,
        spaceBefore=10,
        spaceAfter=5,
    )
    document = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        rightMargin=0.7 * inch,
        leftMargin=0.7 * inch,
        topMargin=0.7 * inch,
        bottomMargin=0.7 * inch,
        title="AI PDF Assistant Report",
    )
    generated_at = datetime.now().astimezone().strftime(
        "%d %B %Y, %I:%M %p %Z"
    )
    story = [
        Paragraph("AI PDF Assistant Report", title_style),
        Paragraph(f"<b>Generated:</b> {escape(generated_at)}", body_style),
        Spacer(1, 8),
        Paragraph("Summary", heading_style),
    ]

    if summary:
        story.append(
            Paragraph(
                f"<b>Language:</b> {escape(summary_language or 'English')}",
                body_style,
            )
        )
        story.append(Paragraph(format_report_text(summary), body_style))
    else:
        story.append(Paragraph("No summary has been generated.", body_style))

    story.append(Paragraph("Questions &amp; Answers", heading_style))

    if chat_history:
        for index, chat in enumerate(chat_history, start=1):
            story.append(
                Paragraph(
                    f"<b>Question {index}:</b> "
                    f"{format_report_text(chat['question'])}",
                    question_style,
                )
            )
            story.append(
                Paragraph(
                    f"<b>Answer:</b> {format_report_text(chat['answer'])}",
                    body_style,
                )
            )
    else:
        story.append(Paragraph("No chat history is available.", body_style))

    story.append(Paragraph("Sources", heading_style))
    sources_added = False

    for index, chunks in enumerate(context_history, start=1):
        source_pages = get_source_pages(chunks)

        if source_pages:
            pages_text = ", ".join(f"Page {page}" for page in source_pages)
            story.append(
                Paragraph(
                    f"<b>Question {index}:</b> {escape(pages_text)}",
                    body_style,
                )
            )
            sources_added = True

    if not sources_added:
        story.append(Paragraph("No source pages are available.", body_style))

    document.build(story)
    report_bytes = buffer.getvalue()
    buffer.close()
    return report_bytes


if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

if "retrieved_context_history" not in st.session_state:
    st.session_state.retrieved_context_history = []

if "chunk_count" not in st.session_state:
    st.session_state.chunk_count = 0

if "extracted_text" not in st.session_state:
    st.session_state.extracted_text = ""

if "suggested_questions" not in st.session_state:
    st.session_state.suggested_questions = []

if "document_summary" not in st.session_state:
    st.session_state.document_summary = ""

if "summary_language" not in st.session_state:
    st.session_state.summary_language = "English"

if "document_summary_language" not in st.session_state:
    st.session_state.document_summary_language = ""

if "document_statistics" not in st.session_state:
    st.session_state.document_statistics = {}


with st.sidebar:
    st.title("📄 PDF Assistant")
    st.subheader("Features")
    st.markdown(
        """
        - PDF Upload
        - Semantic Search
        - Gemini AI
        - FAISS Vector Store
        - AI Question Answering
        """
    )
    st.info("Upload a PDF and start chatting with your document.")
    st.divider()

    if st.button("🗑 Clear Chat", use_container_width=True):
        st.session_state.chat_history = []
        st.session_state.retrieved_context_history = []
        st.rerun()


st.markdown(
    """
    <div style="text-align: center; padding: 1rem 0 1.5rem 0;">
        <h1 style="margin-bottom: 0.35rem;">📄 AI PDF Assistant</h1>
        <p style="color: #B8BDC7; font-size: 1.05rem; margin: 0;">
            Upload any PDF and ask intelligent questions using Gemini AI and
            Semantic Search.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

pdf_docs = st.file_uploader(
    "Upload PDF Files",
    type=["pdf"],
    accept_multiple_files=True,
)

if st.button("Process PDFs", type="primary", use_container_width=True):
    if not pdf_docs:
        st.warning("Please upload at least one PDF before processing.")
    else:
        try:
            with st.spinner("Processing PDF documents..."):
                pages = extract_pages(pdf_docs)
                chunks = split_pages(pages)

                if not chunks:
                    st.warning("No readable text was found in the uploaded PDF.")
                else:
                    vector_store = VectorStore()
                    vector_store.create_index(chunks, get_embedding)

                    st.session_state.vector_store = vector_store
                    st.session_state.chunk_count = len(chunks)
                    st.session_state.extracted_text = "\n\n".join(
                        page["text"] for page in pages
                    )
                    st.session_state.document_statistics = (
                        calculate_document_statistics(pages, chunks)
                    )
                    st.session_state.document_summary = ""
                    st.session_state.document_summary_language = ""
                    st.session_state.suggested_questions = []
                    st.success("PDF processed and FAISS index created successfully.")

            if chunks:
                try:
                    with st.spinner("Generating suggested questions..."):
                        st.session_state.suggested_questions = (
                            generate_suggested_questions(
                                st.session_state.extracted_text
                            )
                        )
                except Exception as error:
                    st.error(friendly_gemini_error(error))
        except Exception as error:
            st.error(friendly_gemini_error(error))

selected_question = None

if "vector_store" in st.session_state:
    metric_chunks, metric_status = st.columns(2)
    with metric_chunks:
        st.metric("Chunks Created", st.session_state.chunk_count)
    with metric_status:
        st.metric("Status", "Ready")

    if st.session_state.document_statistics:
        statistics = st.session_state.document_statistics
        st.markdown("### 📊 Document Statistics")
        stats_columns = st.columns(5)

        with stats_columns[0]:
            st.metric("Total Pages", f"{statistics['pages']:,}")
        with stats_columns[1]:
            st.metric("Total Words", f"{statistics['words']:,}")
        with stats_columns[2]:
            st.metric("Total Characters", f"{statistics['characters']:,}")
        with stats_columns[3]:
            st.metric("Number of Chunks", f"{statistics['chunks']:,}")
        with stats_columns[4]:
            st.metric("Reading Time", f"{statistics['reading_time']:,} mins")

    st.markdown("#### 📄 Summary")
    selected_summary_language = st.selectbox(
        "Summary Language",
        SUMMARY_LANGUAGES,
        key="summary_language",
    )

    if st.button("📄 Generate Summary", use_container_width=True):
        try:
            with st.spinner("🤖 Generating document summary..."):
                st.session_state.document_summary = generate_document_summary(
                    st.session_state.extracted_text,
                    selected_summary_language,
                )
                st.session_state.document_summary_language = (
                    selected_summary_language
                )
            st.success("Document summary generated successfully.")
        except Exception as error:
            st.error(friendly_gemini_error(error))

    if st.session_state.document_summary:
        with st.expander("📄 Document Summary", expanded=True):
            st.caption(
                "Language: "
                f"{st.session_state.document_summary_language or 'English'}"
            )
            st.markdown(st.session_state.document_summary)

    if st.session_state.suggested_questions:
        with st.expander("💡 Suggested Questions", expanded=True):
            for index, suggested_question in enumerate(
                st.session_state.suggested_questions
            ):
                if st.button(
                    suggested_question,
                    key=f"suggested-question-{index}",
                    use_container_width=True,
                ):
                    selected_question = suggested_question

st.divider()

for index, chat in enumerate(st.session_state.chat_history):
    with st.chat_message("user"):
        st.markdown(chat["question"])

    with st.chat_message("assistant"):
        render_answer(chat["answer"])

        if index < len(st.session_state.retrieved_context_history):
            historical_chunks = st.session_state.retrieved_context_history[index]
            show_source_pages(historical_chunks)
            show_retrieved_context(historical_chunks)

typed_question = st.chat_input("Ask a question about the PDF")
question = selected_question or typed_question

if question:
    with st.chat_message("user"):
        st.markdown(question)

    if "vector_store" not in st.session_state:
        with st.chat_message("assistant"):
            st.error("Please upload and process a PDF first.")
    else:
        relevant_chunks = []

        with st.chat_message("assistant"):
            with st.spinner("🤖 Thinking..."):
                try:
                    query_embedding = get_embedding(question)
                    relevant_chunks = st.session_state.vector_store.search(
                        query_embedding
                    )
                    context = "\n\n".join(
                        f"[Page {chunk.get('page', 'Unknown')}]\n"
                        f"{get_chunk_text(chunk)}"
                        if isinstance(chunk, dict)
                        else get_chunk_text(chunk)
                        for chunk in relevant_chunks
                    )

                    prompt = f"""You are an intelligent PDF assistant.

Answer only from the provided context.

If the answer is not available in the document, respond:

\"Information not found in the uploaded PDF.\"

Context:
{context}

Question:
{question}
"""
                    answer = generate_gemini_content(prompt)
                except Exception as error:
                    answer = friendly_gemini_error(error)

            render_answer(answer)
            show_source_pages(relevant_chunks)
            show_retrieved_context(relevant_chunks)

        st.session_state.chat_history.append(
            {
                "question": question,
                "answer": answer,
            }
        )
        st.session_state.retrieved_context_history.append(relevant_chunks)

with st.sidebar:
    st.divider()
    has_report_content = bool(
        st.session_state.chat_history or st.session_state.document_summary
    )
    report_data = b""

    if has_report_content:
        try:
            report_data = build_pdf_report(
                st.session_state.chat_history,
                st.session_state.document_summary,
                st.session_state.document_summary_language,
                st.session_state.retrieved_context_history,
            )
        except Exception:
            st.error("Unable to generate the PDF report. Please try again.")

    if st.download_button(
        "📥 Export Chat",
        data=report_data,
        file_name="pdf_assistant_report.pdf",
        mime="application/pdf",
        disabled=not report_data,
        use_container_width=True,
    ):
        st.success("PDF report generated successfully.")

st.markdown(
    """
    <div style="text-align: center; color: #8B909A; padding: 2.5rem 0 1rem 0;">
        Built with Streamlit • Gemini AI • FAISS
    </div>
    """,
    unsafe_allow_html=True,
)
