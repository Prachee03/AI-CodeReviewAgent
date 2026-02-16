"""
Code Review Agent — Streamlit frontend.
Import project folder or upload files, then run AI code review (Gemini + LangGraph).
"""
import os
import sys
import time
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent

# Avoid x86_64 pydantic on arm64 Mac: require running with project venv
if ".venv" not in os.path.normpath(sys.executable):
    venv_python = _PROJECT_ROOT / ".venv" / "bin" / "python"
    if venv_python.exists():
        print("Use the project venv so dependencies match your Mac (arm64):", file=sys.stderr)
        print("  source .venv/bin/activate && streamlit run app.py", file=sys.stderr)
        print("or run:  ./run.sh", file=sys.stderr)
        sys.exit(1)

# Load .env from project root so Gemini API key is available
try:
    from dotenv import load_dotenv
    load_dotenv(_PROJECT_ROOT / ".env")
except ImportError:
    pass

sys.path.insert(0, str(_PROJECT_ROOT))

import streamlit as st

# Models available for your API key (from ListModels)
AVAILABLE_MODELS = [
    ("Gemini 2.5 Flash", "gemini-2.5-flash"),
    ("Gemini 2.5 Pro", "gemini-2.5-pro"),
    ("Gemini 2.0 Flash", "gemini-2.0-flash"),
    ("Gemini 2.0 Flash 001", "gemini-2.0-flash-001"),
    ("Gemini 2.0 Flash-Lite", "gemini-2.0-flash-lite"),
    ("Gemini 2.0 Flash-Lite 001", "gemini-2.0-flash-lite-001"),
    ("Gemini 2.5 Flash-Lite", "gemini-2.5-flash-lite"),
]

# Supported code extensions and language names for the agent
CODE_EXTENSIONS = {
    ".py": "python",
    ".js": "javascript",
    ".jsx": "javascript",
    ".ts": "typescript",
    ".tsx": "typescript",
    ".go": "go",
    ".rs": "rust",
    ".java": "java",
    ".rb": "ruby",
    ".php": "php",
    ".c": "c",
    ".h": "c",
    ".cpp": "cpp",
    ".cc": "cpp",
    ".hpp": "cpp",
    ".cs": "csharp",
    ".swift": "swift",
    ".kt": "kotlin",
    ".scala": "scala",
    ".r": "r",
    ".sql": "sql",
    ".sh": "shell",
    ".bash": "shell",
    ".yaml": "yaml",
    ".yml": "yaml",
    ".json": "json",
}


def get_language_for_path(file_path: str) -> str:
    ext = Path(file_path).suffix.lower()
    return CODE_EXTENSIONS.get(ext, "python")


def collect_files_from_folder(folder_path: str) -> list[tuple[str, str]]:
    """Return list of (relative_path, absolute_path) for code files under folder_path."""
    root = Path(folder_path).resolve()
    if not root.is_dir():
        return []
    out = []
    for path in root.rglob("*"):
        if path.is_file() and path.suffix.lower() in CODE_EXTENSIONS:
            try:
                rel = path.relative_to(root)
            except ValueError:
                rel = path
            out.append((str(rel), str(path)))
    return sorted(out, key=lambda x: x[0])


def read_file_content(path: str) -> str:
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            return f.read()
    except Exception as e:
        return f"# Error reading file: {e}"


def run_review_for_file(
    code: str,
    language: str,
    model: str | None,
    max_code_chars: int | None = None,
    max_output_tokens: int | None = None,
    delay_between_calls_seconds: int = 0,
) -> dict:
    from agent import run_review
    return run_review(
        code=code,
        language=language,
        model=model,
        max_code_chars=max_code_chars,
        max_output_tokens=max_output_tokens,
        delay_between_calls_seconds=delay_between_calls_seconds,
    )


# --- Page config and styling ---
st.set_page_config(
    page_title="Code Review Agent",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown("""
<style>
    .stExpander { border-left: 3px solid #1f77b4; }
    .review-section { padding: 0.5rem 0; }
    .file-badge { display: inline-block; padding: 0.2rem 0.5rem; border-radius: 4px; background: #333; color: #eee; font-size: 0.85rem; margin-bottom: 0.5rem; }
    div[data-testid="stExpander"] div[data-testid="stExpanderDetails"] { background: #0e1117; }
</style>
""", unsafe_allow_html=True)


# --- Header ---
st.title("🔍 Code Review Agent")
st.caption("Import a project folder or upload files, then run AI-powered code review (LangGraph + Gemini).")

# --- Settings ---
with st.expander("⚙️ Settings"):
    st.info("API Key is loaded from `GEMINI_API_KEY` or `GOOGLE_API_KEY` in environment variables (e.g., .env file).")

    current_model = os.environ.get("GEMINI_MODEL", "gemini-2.0-flash")
    model_options = [m[1] for m in AVAILABLE_MODELS]
    model_index = model_options.index(current_model) if current_model in model_options else 0
    model = st.selectbox(
        "Model",
        options=model_options,
        index=model_index,
        format_func=lambda id: next((m[0] for m in AVAILABLE_MODELS if m[1] == id), id),
        help="Models available for your API key.",
    )
    if model:
        os.environ["GEMINI_MODEL"] = model

    st.divider()
    use_limits = st.checkbox(
        "Limit usage (recommended for free tier)",
        value=True,
        help="Truncate large files and cap output to stay within daily quota.",
    )
    max_code_chars: int | None = None
    max_output_tokens: int | None = None
    max_files = 99
    if use_limits:
        col1, col2 = st.columns(2)
        with col1:
            max_code_chars = st.number_input(
                "Max characters per file",
                min_value=500,
                max_value=20000,
                value=2000,
                step=500,
            )
            max_files = st.number_input(
                "Max files per run",
                min_value=1,
                max_value=50,
                value=3,
            )
        with col2:
            max_output_tokens = st.number_input(
                "Max output tokens per section",
                min_value=128,
                max_value=2048,
                value=256,
                step=128,
            )
        st.caption("Free tier: ~5–15 req/min, low daily limit. 429 = quota exceeded. Try 1 file. Daily reset: midnight PT.")

# --- Import source ---
st.divider()
source = st.radio(
    "Choose how to load code",
    ["Upload files", "Project folder path"],
    horizontal=True,
)

# --- Source-specific UI ---
files_to_review: list[tuple[str, str, str]] = []  # (display_name, code, language)

if source == "Upload files":
    uploaded = st.file_uploader(
        "Upload one or more code files",
        type=list(set(ext.lstrip(".") for ext in CODE_EXTENSIONS)),
        accept_multiple_files=True,
        label_visibility="collapsed",
    )
    if uploaded:
        for f in uploaded:
            name = f.name
            code = f.read().decode("utf-8", errors="replace")
            lang = get_language_for_path(name)
            files_to_review.append((name, code, lang))

else:
    folder_path = st.text_input(
        "Project folder path",
        placeholder="/path/to/your/project",
        help="Absolute path to the project directory. All code files under it will be listed.",
    )
    if folder_path and folder_path.strip():
        pairs = collect_files_from_folder(folder_path.strip())
        if not pairs:
            st.warning("No code files found in that folder, or path is invalid.")
        else:
            st.session_state["folder_file_list"] = pairs
            options = [f"{rel} ({Path(abs).suffix})" for rel, abs in pairs]
            selected = st.multiselect(
                "Select files to review",
                options=options,
                default=options[:10] if len(options) <= 20 else [],
                help="Select one or more files. Large lists are truncated by default.",
            )
            for opt in selected:
                rel = opt.split(" (")[0]
                abs_path = next((a for r, a in pairs if r == rel), None)
                if abs_path:
                    code = read_file_content(abs_path)
                    lang = get_language_for_path(abs_path)
                    files_to_review.append((rel, code, lang))

# --- Run review and show results ---
if files_to_review:
    if use_limits and max_files < len(files_to_review):
        files_to_review = files_to_review[:max_files]
        st.caption(f"Limiting to first **{max_files}** file(s) (quota setting).")
    st.subheader(f"📋 {len(files_to_review)} file(s) selected")
    if st.button("Run code review", type="primary", use_container_width=True):
        if not (os.environ.get("GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY")):
            st.error("Set GEMINI_API_KEY in your .env file (see .env.example).")
        else:
            progress = st.progress(0, text="Running review...")
            results = []
            delay_between_calls = 13 if use_limits else 0
            delay_between_files = 50 if use_limits else 0
            for i, (name, code, lang) in enumerate(files_to_review):
                progress.progress((i + 1) / len(files_to_review), text=f"Reviewing {name}...")
                try:
                    out = run_review_for_file(
                        code, lang, model or None,
                        max_code_chars=max_code_chars,
                        max_output_tokens=max_output_tokens,
                        delay_between_calls_seconds=delay_between_calls,
                    )
                    results.append((name, code, lang, out))
                except Exception as e:
                    results.append((name, code, lang, {"error": str(e)}))
                if delay_between_files > 0 and i < len(files_to_review) - 1:
                    progress.progress((i + 1) / len(files_to_review), text=f"Rate limit: waiting {delay_between_files}s before next file...")
                    time.sleep(delay_between_files)
            progress.empty()

            st.divider()
            st.subheader("Review results")

            for name, code, lang, out in results:
                with st.expander(f"📄 **{name}** ({lang})", expanded=True):
                    if "error" in out:
                        st.error(out["error"])
                        continue
                    if out.get("_truncated"):
                        st.caption("⚠️ Code was truncated for quota; review is partial.")
                    col1, col2 = st.columns([1, 1])
                    with col1:
                        st.markdown("**Code**")
                        st.code(code, language=lang, line_numbers=True)
                    with col2:
                        st.markdown("**Security**")
                        st.markdown(out.get("security_findings") or "_No output_")
                        st.markdown("**Style & best practices**")
                        st.markdown(out.get("style_findings") or "_No output_")
                        st.markdown("**Suggestions**")
                        st.markdown(out.get("suggestions") or "_No output_")
                        st.markdown("**Summary**")
                        st.info(out.get("summary") or "_No output_")
else:
    if source == "Project folder path":
        st.info("Enter a folder path above and select files to review.")
    else:
        st.info("Upload one or more code files to run the review.")
