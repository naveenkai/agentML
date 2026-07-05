"""CSV upload routes.

Endpoints:
    POST /api/upload           — single file (handles new session OR
                                 appending to an existing session)
    POST /api/upload-multiple  — bulk upload, each file becomes a
                                 separately named DataFrame in the kernel

Flow for a single upload:
    1. Validate extension (.csv) + size (≤ 50 MB)
    2. Try to parse with utf-8/latin-1/cp1252/iso-8859-1 fallbacks
    3. Sanitize the filename (path-traversal defense)
    4. Derive a Python-valid variable name from the filename
       (e.g. "Sales (2024).csv" → "sales_2024", deduped if taken)
    5. Persist file to {UPLOAD_DIR}/{session_id}_{safe_name}
    6. Create or fetch the session
    7. Load into the kernel via executor.load_dataset_as(path, var_name)
    8. Build dataset_info text (shape, columns, dtypes, nulls)
    9. Persist session to SQLite, save a system "uploaded" message
   10. Return shape + columns + preview to the frontend
"""

# ── stdlib ─────────────────────────────────────────────────────────
import keyword
import os
import re
import uuid
from typing import Optional, List

# ── Third-party (pandas for parsing + FastAPI for routing) ─────────
import pandas as pd
from fastapi import APIRouter, UploadFile, File, Form, HTTPException

# ── Internal: schemas, session lifecycle, data helpers, DB ─────────
from api.schemas import UploadResponse, MultiUploadResponse, FileInfo
from utils.session_manager import create_session, get_session, persist_session, UPLOAD_DIR
from utils.data_utils import get_column_info, get_preview
from utils.timeutil import iso_utc
from db.database import save_message

router = APIRouter()

MAX_UPLOAD_BYTES = 50 * 1024 * 1024  # 50 MB
_READ_CHUNK = 1024 * 1024  # 1 MB


def _require_csv(filename: Optional[str]) -> str:
    """Reject uploads that aren't a .csv (and multipart parts with no filename)."""
    if not filename or not filename.lower().endswith(".csv"):
        raise HTTPException(status_code=400, detail="Only CSV files are supported")
    return filename


async def _read_capped(file: UploadFile) -> bytes:
    """Read an upload in chunks, aborting as soon as it exceeds MAX_UPLOAD_BYTES.

    Reading the whole body first and checking the length afterwards lets a
    client stream gigabytes onto disk/RAM before we reject it. Bailing at the
    limit bounds the work an unauthenticated caller can force.
    """
    chunks = []
    total = 0
    while True:
        chunk = await file.read(_READ_CHUNK)
        if not chunk:
            break
        total += len(chunk)
        if total > MAX_UPLOAD_BYTES:
            raise HTTPException(
                status_code=413,
                detail=f"File too large. Maximum size is {MAX_UPLOAD_BYTES // (1024 * 1024)} MB.",
            )
        chunks.append(chunk)
    return b"".join(chunks)


# Reserved names that shouldn't be used as variable names
_RESERVED = {'pd', 'np', 'plt', 'sns', 'os', 'sys', 'print', 'data', 'df',
             'list', 'dict', 'set', 'str', 'int', 'float', 'bool', 'type'}


def _sanitize_filename(filename: str) -> str:
    """Sanitize uploaded filename to prevent path traversal.

    Strips directory separators, null bytes, and limits length.
    """
    filename = os.path.basename(filename)
    filename = filename.replace("\x00", "")
    filename = filename.replace("/", "_").replace("\\", "_")
    filename = re.sub(r'[<>:"|?*]', '_', filename)
    if len(filename) > 200:
        name, ext = os.path.splitext(filename)
        filename = name[:200 - len(ext)] + ext
    if not filename or filename == ".csv":
        filename = "upload.csv"
    return filename


def _filename_to_var(filename: str, existing_vars: list | None = None) -> str:
    """Derive a valid Python variable name from a filename.

    'brain_tumor.csv' → 'brain_tumor'
    'Sales Data (2024).csv' → 'sales_data_2024'
    '123data.csv' → 'data_123data'
    """
    existing_vars = existing_vars or []
    name = os.path.splitext(filename)[0]
    name = re.sub(r'[^a-zA-Z0-9_]', '_', name)
    name = re.sub(r'_+', '_', name).strip('_').lower()
    if not name or name[0].isdigit():
        name = f"data_{name}" if name else "data"
    if name in _RESERVED or keyword.iskeyword(name):
        name = f"{name}_df"
    # Deduplicate
    base = name
    counter = 2
    while name in existing_vars:
        name = f"{base}_{counter}"
        counter += 1
    return name


def _parse_csv(content: bytes):
    """Parse CSV content with encoding fallbacks. Returns (df, warning)."""
    import io
    parse_warning = ""
    df = None
    encodings = ["utf-8", "latin-1", "cp1252", "iso-8859-1"]

    for enc in encodings:
        try:
            df = pd.read_csv(io.BytesIO(content), encoding=enc)
            if enc != "utf-8":
                parse_warning = f" (detected {enc} encoding)"
            break
        except UnicodeDecodeError:
            continue
        except Exception:
            try:
                df = pd.read_csv(io.BytesIO(content), encoding=enc, on_bad_lines="skip")
                parse_warning = f" (some malformed rows were skipped, {enc} encoding)"
                break
            except Exception:
                continue

    if df is None:
        try:
            df = pd.read_csv(
                io.BytesIO(content), sep=None, engine="python",
                encoding="latin-1", on_bad_lines="skip",
            )
            parse_warning = " (auto-detected separator and encoding; some rows may have been skipped)"
        except Exception as e:
            raise HTTPException(status_code=400, detail=f"Failed to parse CSV: {str(e)}")

    if df is None or df.empty:
        raise HTTPException(status_code=400, detail="The uploaded CSV file is empty")

    return df, parse_warning


def _single_file_info(filename: str, var_name: str, df) -> str:
    """dataset_info text for a session holding one DataFrame."""
    info = (
        f"File: {filename} (variable: `{var_name}`)\n"
        f"Shape: {df.shape[0]} rows x {df.shape[1]} columns\n"
        f"Columns: {', '.join(df.columns.tolist())}\n"
        f"Dtypes:\n{df.dtypes.to_string()}\n"
    )
    nulls = df.isnull().sum()
    if nulls.any():
        info += f"\nMissing values:\n{nulls[nulls > 0].to_string()}"
    return info


def _multi_file_info(var_name: str, filename: str, df) -> str:
    """Indented per-file dataset_info block for a multi-file session."""
    info = (
        f"**{var_name}** ← {filename}\n"
        f"  Shape: {df.shape[0]} rows x {df.shape[1]} columns\n"
        f"  Columns: {', '.join(df.columns.tolist())}\n"
        f"  Dtypes:\n{df.dtypes.to_string()}\n"
    )
    nulls = df.isnull().sum()
    if nulls.any():
        info += f"\n  Missing values:\n{nulls[nulls > 0].to_string()}"
    return info


@router.post("/upload", response_model=UploadResponse)
async def upload_csv(
    file: UploadFile = File(...),
    session_id: Optional[str] = Form(default=None),
):
    _require_csv(file.filename)

    content = await _read_capped(file)

    df, parse_warning = _parse_csv(content)

    # Check if uploading to an existing session
    session = None
    if session_id:
        session = get_session(session_id)

    if session and session.file_names and not session.read_only:
        # ── Append to existing session (sequential multi-file upload) ──
        existing_vars = session.var_names
        var_name = _filename_to_var(file.filename, existing_vars)

        safe_name = _sanitize_filename(file.filename)
        file_path = os.path.join(UPLOAD_DIR, f"{session_id}_{safe_name}")
        with open(file_path, "wb") as f:
            f.write(content)

        session.file_names.append(file.filename)
        session.file_paths.append(file_path)
        session.var_names.append(var_name)
        session.executor.load_dataset_as(file_path, var_name)

        # Build new file's detailed info
        new_file_info = _multi_file_info(var_name, file.filename, df)

        # Append new file info to existing dataset_info
        if session.dataset_info.startswith("Multiple datasets"):
            session.dataset_info += f"\n\n{new_file_info}"
        else:
            first_var = session.var_names[0] if session.var_names else "data"
            combined = f"Multiple datasets loaded ({len(session.file_names)} files):\n\n"
            combined += f"**{first_var}** ← {session.file_names[0]}\n{session.dataset_info}\n\n"
            combined += new_file_info
            session.dataset_info = combined

    elif session and not session.file_names and not session.read_only:
        # ── First file upload to existing chat-only session ──
        var_name = _filename_to_var(file.filename)

        safe_name = _sanitize_filename(file.filename)
        file_path = os.path.join(UPLOAD_DIR, f"{session_id}_{safe_name}")
        with open(file_path, "wb") as f:
            f.write(content)

        session.file_names = [file.filename]
        session.file_paths = [file_path]
        session.var_names = [var_name]
        session.executor.load_dataset_as(file_path, var_name)

        session.dataset_info = _single_file_info(file.filename, var_name, df)

    elif session and session.read_only:
        # ── Re-upload to expired session — replace everything ──
        from executor.notebook import NotebookExecutor
        var_name = _filename_to_var(file.filename)

        safe_name = _sanitize_filename(file.filename)
        file_path = os.path.join(UPLOAD_DIR, f"{session_id}_{safe_name}")
        with open(file_path, "wb") as f:
            f.write(content)

        session.file_names = [file.filename]
        session.file_paths = [file_path]
        session.var_names = [var_name]
        session.read_only = False
        session.executor = NotebookExecutor()
        session.executor.load_dataset_as(file_path, var_name)

        session.dataset_info = _single_file_info(file.filename, var_name, df)

    else:
        # ── New session — first file ──
        session_id = str(uuid.uuid4())
        var_name = _filename_to_var(file.filename)

        safe_name = _sanitize_filename(file.filename)
        file_path = os.path.join(UPLOAD_DIR, f"{session_id}_{safe_name}")
        with open(file_path, "wb") as f:
            f.write(content)

        session = create_session(session_id)
        session.file_names = [file.filename]
        session.file_paths = [file_path]
        session.var_names = [var_name]
        session.executor.load_dataset_as(file_path, var_name)

        session.dataset_info = _single_file_info(file.filename, var_name, df)

    # Persist session to SQLite
    persist_session(session)

    # Save system message about upload
    upload_msg = f"**{file.filename}** uploaded as `{var_name}` — {df.shape[0]} rows, {df.shape[1]} columns."
    if parse_warning:
        upload_msg += f"\n⚠️ Note{parse_warning}"
    save_message(session_id, "system", [
        {"type": "text", "content": upload_msg}
    ], iso_utc())

    return UploadResponse(
        session_id=session_id,
        file_name=file.filename,
        var_name=var_name,
        shape=[df.shape[0], df.shape[1]],
        columns=get_column_info(df),
        preview=get_preview(df),
        dataset_info=session.dataset_info,
    )


@router.post("/upload-multiple", response_model=MultiUploadResponse)
async def upload_multiple_csv(
    files: List[UploadFile] = File(...),
    session_id: Optional[str] = Form(default=None),
):
    """Upload multiple CSV files. Each becomes a separate DataFrame (df, df2, df3, ...)."""
    if not files:
        raise HTTPException(status_code=400, detail="No files provided")

    if len(files) > 10:
        raise HTTPException(status_code=400, detail="Maximum 10 files per upload")

    # Validate all files first
    for f in files:
        _require_csv(f.filename)

    # Read all file contents (each capped, and the batch capped in aggregate so
    # 10 files can't sum to 500 MB of buffered data).
    file_contents = []
    batch_total = 0
    for f in files:
        content = await _read_capped(f)
        batch_total += len(content)
        if batch_total > MAX_UPLOAD_BYTES:
            raise HTTPException(
                status_code=413,
                detail=f"Total upload too large. Maximum combined size is {MAX_UPLOAD_BYTES // (1024 * 1024)} MB.",
            )
        file_contents.append((f.filename, content))

    # Get or create session
    session = None
    if session_id:
        session = get_session(session_id)

    if session and session.read_only:
        # Re-upload to an EXPIRED session — start fresh (the kernel/files are gone).
        from executor.notebook import NotebookExecutor
        session.file_names = []
        session.file_paths = []
        session.var_names = []
        session.read_only = False
        session.executor = NotebookExecutor()
    elif not session:
        session_id = str(uuid.uuid4())
        session = create_session(session_id)
    # else: active session with data — APPEND these files (never wipe existing data).

    # Seed dedup with already-loaded var names so appended files don't collide.
    appending = len(session.file_names) > 0
    assigned_vars = list(session.var_names)
    file_infos = []
    all_dataset_info = []

    for idx, (filename, content) in enumerate(file_contents):
        df, parse_warning = _parse_csv(content)
        var_name = _filename_to_var(filename, assigned_vars)
        assigned_vars.append(var_name)

        # Save file to disk
        safe_name = _sanitize_filename(filename)
        file_path = os.path.join(UPLOAD_DIR, f"{session_id}_{safe_name}")
        with open(file_path, "wb") as fout:
            fout.write(content)

        session.file_names.append(filename)
        session.file_paths.append(file_path)
        session.var_names.append(var_name)

        # Load into kernel with derived variable name
        session.executor.load_dataset_as(file_path, var_name)

        # Build per-file info
        info = _multi_file_info(var_name, filename, df)
        if parse_warning:
            info += f"\n  ⚠️ Note{parse_warning}"
        all_dataset_info.append(info)

        file_infos.append(FileInfo(
            file_name=filename,
            var_name=var_name,
            shape=[df.shape[0], df.shape[1]],
            columns=get_column_info(df),
        ))

    # Combined dataset info for agent context. When appending to a session that
    # already has data, keep the existing info and add the new files.
    new_info_block = "\n\n".join(all_dataset_info)
    if appending and session.dataset_info:
        if session.dataset_info.startswith("Multiple datasets"):
            session.dataset_info = f"{session.dataset_info}\n\n{new_info_block}"
        else:
            session.dataset_info = (
                f"Multiple datasets loaded ({len(session.file_names)} files):\n\n"
                f"{session.dataset_info}\n\n{new_info_block}"
            )
    else:
        session.dataset_info = (
            f"Multiple datasets loaded ({len(session.file_names)} files):\n\n{new_info_block}"
        )
    combined_info = session.dataset_info

    # Persist session to SQLite
    persist_session(session)

    # Save system message about upload
    file_summaries = [
        f"**{fi.file_name}** → `{fi.var_name}` ({fi.shape[0]} rows, {fi.shape[1]} cols)"
        for fi in file_infos
    ]
    upload_msg = f"{len(file_infos)} files uploaded:\n" + "\n".join(f"- {s}" for s in file_summaries)
    save_message(session_id, "system", [
        {"type": "text", "content": upload_msg}
    ], iso_utc())

    return MultiUploadResponse(
        session_id=session_id,
        files=file_infos,
        dataset_info=combined_info,
    )
