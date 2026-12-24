"""Survey on Live-Streaming Shopping and Consumer Behavior.

Student survey:        https://your-app/
Researcher dashboard:  https://your-app/?page=admin

Researchers can also upload other questionnaires on the dashboard. Each one gets its own link,
https://your-app/?s=<questionnaire id>, and each researcher sees only their own results.

Settings (Streamlit secrets or environment variables), all optional except DATABASE_URL online:
  DATABASE_URL         postgresql://...  Without it, answers go to a local SQLite file.
  ADMIN_USERNAME       Administrator account: sees every questionnaire and can reset passwords.
                       (For several administrators, use an ADMIN_USERS table of name = "hash".)
  ADMIN_PASSWORD_HASH  Create it with: python survey_data_collection_app.py hash-password
  PUBLIC_URL           Address used for links and QR codes (default: the address in the browser).
  ALLOW_SIGNUP         "false" stops new researcher accounts.
  SIGNUP_CODE          New researchers must type this code to create an account.
  ONE_PER_BROWSER      "false" allows several answers from one browser.
  TIMEZONE             For example Asia/Shanghai (the default) or Africa/Monrovia.
"""

import csv
import hashlib
import hmac
import json
import logging
import os
import re
import secrets
import sqlite3
import sys
import threading
import time
import zipfile
from contextlib import contextmanager
from datetime import datetime, timezone
from getpass import getpass
from io import BytesIO, StringIO
from xml.etree import ElementTree
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageDraw
from reportlab.graphics.barcode import qrencoder
from scipy import stats

log = logging.getLogger("survey")

# ------------------------------------------------------------
# Question types
# ------------------------------------------------------------
SCALE, CHOICE, MULTI, TEXT, NUMBER = "Scale", "Single choice", "Multiple choice", "Text", "Number"
TYPES = [SCALE, CHOICE, MULTI, TEXT, NUMBER]
WITH_OPTIONS = (SCALE, CHOICE, MULTI)
LIKERT = [
    "Strongly disagree",
    "Disagree",
    "Neither agree nor disagree",
    "Agree",
    "Strongly agree",
]

def make_question(text, section="Questions", code="", kind=TEXT, options=(), required=True, reverse=False):
    return {"section": section, "code": code, "text": text, "type": kind,
            "options": list(options), "required": required, "reverse": reverse}


# ------------------------------------------------------------
# The main survey, shown at the app's own address
# ------------------------------------------------------------
# It is copied into the database the first time the app starts. After that, edit it on the
# dashboard (Settings > Edit questions), which is possible until the first answer arrives.
MAIN_SURVEY_ID = "live-streaming"
AGREEMENT = ["Strongly Disagree", "Disagree", "Neutral", "Agree", "Strongly Agree"]
SCREENING = "Demographics and Screening"
STATEMENTS = {  # section: (code, statements)
    "Streamer Trust": ("ST", [
        "I trust the product recommendations made by the live-streamers I watch.",
        "Live-streamers I watch seem knowledgeable about the products they sell.",
        "I believe the live-streamers I watch are honest with their audience.",
        "I feel confident in the products recommended by the streamers I follow.",
    ]),
    "Price Promotion Perception": ("PP", [
        "The price discounts offered in live-streams are very attractive.",
        "I often feel that I am getting a great deal when I buy something from a live-stream.",
        "The limited-time offers in a live-stream create a sense of urgency that makes me want to buy.",
    ]),
    "Perceived Pleasure/Arousal": ("PA", [
        "Watching a live-stream shopping session is a fun experience.",
        "I feel excited while watching a live-stream shopping session.",
        "The live-streaming environment is engaging and entertaining.",
    ]),
    "Impulse Buying Behavior": ("IB", [
        "I often buy things on a live-stream that I had not planned to buy.",
        "I frequently make unplanned purchases during live-streaming sessions.",
        "The urge to buy something during a live-stream can be very strong, even if I know I shouldn't.",
    ]),
}
MAIN_SURVEY = {
    "title": "Survey on Live-Streaming Shopping and Consumer Behavior",
    "intro": "Dear Student, we invite you to participate in a short survey for a student research project. "
             "This survey aims to understand the factors that influence consumer behavior in live-streaming shopping. "
             "Your participation is voluntary, and your responses will be kept completely anonymous and confidential. "
             "The survey will take approximately 5 minutes to complete. Thank you for your valuable time!",
    "instructions": {
        section: ("Based on your general experience watching live-stream shopping, please" if number == 0 else "Please")
        + " indicate your level of agreement with the following statements."
        for number, section in enumerate(STATEMENTS)
    },
    "questions": [
        make_question("Have you ever watched any live-streaming shopping content "
                      "(e.g., on Douyin, Taobao Live, Xiaohongshu)?", SCREENING, "watched_live", CHOICE,
                      ["Yes", "No (if No, please exit the survey)"]),
        make_question("What is your gender?", SCREENING, "gender", CHOICE, ["Male", "Female", "Prefer not to say"]),
        make_question("What is your current year of study?", SCREENING, "study_year", CHOICE,
                      ["Freshman", "Sophomore", "Junior", "Senior", "Postgraduate"]),
        make_question("What is your approximate monthly spending money (allowance + part-time income)?",
                      SCREENING, "monthly_spending", CHOICE,
                      ["Less than 1500 RMB", "1500-2500 RMB", "2500-3500 RMB", "More than 3500 RMB"]),
        *(make_question(text, section, f"{code}{number}", SCALE, AGREEMENT)
          for section, (code, texts) in STATEMENTS.items() for number, text in enumerate(texts, start=1)),
    ],
}

DEVICE_COOKIE = "survey_device"
MAX_LOGIN_FAILURES = 5
LOCKOUT_SECONDS = 15 * 60
SESSION_SECONDS = 60 * 60
MAX_SIGNUPS_PER_HOUR = 30
MIN_PASSWORD = 10
MAX_UPLOAD_BYTES = 10 * 1024 * 1024
MAX_UNPACKED_BYTES = 100 * 1024 * 1024
MAX_QUESTIONS = 300
MAX_TEXT_ANSWER = 2000
RESERVED_CODES = {"id", "submitted_at", "submitted_at_local", "consent"}


# ------------------------------------------------------------
# Settings (Streamlit secrets first, then environment variables)
# ------------------------------------------------------------
def setting(name, default=""):
    try:
        if name in st.secrets:  # raises if there is no secrets.toml at all
            return st.secrets[name]
    except FileNotFoundError:
        pass
    return os.getenv(name, default)


def switched_on(name):
    return str(setting(name, "true")).strip().lower() not in ("false", "0", "no")


def local_zone():
    """(time zone, name to show)"""
    name = str(setting("TIMEZONE", "Asia/Shanghai")).strip()
    try:
        return ZoneInfo(name), name.split("/")[-1].replace("_", " ")
    except (ValueError, OSError, KeyError):  # an unknown name
        return timezone.utc, "UTC"


def digest(value):
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


# ------------------------------------------------------------
# Database: PostgreSQL in the cloud, SQLite for local testing
# ------------------------------------------------------------
class DuplicateSubmission(Exception):
    pass


def database_url():
    url = str(setting("DATABASE_URL", "")).strip()
    if url and not url.startswith(("postgres://", "postgresql://")):
        # Never fall back to a local file when a cloud database was intended.
        raise ValueError("DATABASE_URL must start with postgresql://")
    return url


def using_postgres():
    return bool(database_url())


@contextmanager
def connect_db():
    """One short-lived connection: commit on success, always close."""
    if using_postgres():
        import psycopg

        # prepare_threshold=None keeps connection poolers (e.g. PgBouncer) happy.
        connection = psycopg.connect(database_url(), connect_timeout=15, prepare_threshold=None)
    else:
        connection = sqlite3.connect(str(setting("SURVEY_DB_PATH", "survey_responses.db")), timeout=30)
    try:
        yield connection
        connection.commit()
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()


def sql(query):
    return query.replace("?", "%s") if using_postgres() else query


def integrity_errors():
    if using_postgres():
        import psycopg

        return (psycopg.IntegrityError,)
    return (sqlite3.IntegrityError,)


def now_utc():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@st.cache_resource
def init_db():
    """Create any tables, and the main survey, that do not exist yet. Existing data is never changed."""
    id_type = "BIGSERIAL PRIMARY KEY" if using_postgres() else "INTEGER PRIMARY KEY AUTOINCREMENT"
    with connect_db() as conn:
        conn.execute(
            """CREATE TABLE IF NOT EXISTS surveys (
                id TEXT PRIMARY KEY, owner TEXT NOT NULL, status TEXT NOT NULL,
                definition_json TEXT NOT NULL, target INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL, updated_at TEXT NOT NULL)"""
        )
        conn.execute(
            f"""CREATE TABLE IF NOT EXISTS survey_responses (
                id {id_type}, survey_id TEXT NOT NULL REFERENCES surveys(id),
                submitted_at TEXT NOT NULL, answers_json TEXT NOT NULL,
                submission_id TEXT NOT NULL UNIQUE, device_hash TEXT, code_hash TEXT,
                UNIQUE (survey_id, device_hash), UNIQUE (survey_id, code_hash))"""
        )
        conn.execute(
            """CREATE TABLE IF NOT EXISTS survey_codes (
                survey_id TEXT NOT NULL REFERENCES surveys(id), code_hash TEXT NOT NULL,
                PRIMARY KEY (survey_id, code_hash))"""
        )
        conn.execute(
            """CREATE TABLE IF NOT EXISTS researchers (
                username TEXT PRIMARY KEY, password_hash TEXT NOT NULL, created_at TEXT NOT NULL)"""
        )
        conn.execute(  # no owner: only administrators see the results of the main survey
            sql("INSERT INTO surveys (id, owner, status, definition_json, target, created_at, updated_at) "
                "VALUES (?, '', 'open', ?, 0, ?, ?) ON CONFLICT DO NOTHING"),
            (MAIN_SURVEY_ID, json.dumps(MAIN_SURVEY, ensure_ascii=False), now_utc(), now_utc()),
        )
    return True


# ---------------- questionnaires ----------------
SURVEY_COLUMNS = "id, owner, status, definition_json, target, created_at"


def survey_from_row(row):
    survey = dict(zip(SURVEY_COLUMNS.split(", "), row))
    survey["definition"] = json.loads(survey.pop("definition_json"))
    survey["title"] = survey["definition"]["title"]
    return survey


def get_survey(survey_id):
    with connect_db() as conn:
        row = conn.execute(sql(f"SELECT {SURVEY_COLUMNS} FROM surveys WHERE id = ?"), (survey_id,)).fetchone()
    return survey_from_row(row) if row else None


def visible_surveys(user):
    """A researcher sees only their own questionnaires; an administrator sees all of them."""
    query, values = f"SELECT {SURVEY_COLUMNS} FROM surveys", ()
    if not is_admin(user):
        query, values = query + " WHERE owner = ?", (user,)
    with connect_db() as conn:
        rows = conn.execute(sql(query + " ORDER BY created_at DESC, id"), values).fetchall()
    return [survey_from_row(row) for row in rows]


def create_survey(owner, definition, status):
    survey_id = "".join(secrets.choice("abcdefghjkmnpqrstuvwxyz23456789") for _ in range(10))
    with connect_db() as conn:
        conn.execute(
            sql("INSERT INTO surveys (id, owner, status, definition_json, target, created_at, updated_at) "
                "VALUES (?, ?, ?, ?, 0, ?, ?)"),
            (survey_id, owner, status, json.dumps(definition, ensure_ascii=False), now_utc(), now_utc()),
        )
    return survey_id


def replace_definition(survey_id, definition, status):
    """Change the questions. Refused (returns False) once anybody has answered."""
    with connect_db() as conn:
        cursor = conn.execute(
            sql("UPDATE surveys SET definition_json = ?, status = ?, updated_at = ? WHERE id = ? "
                "AND NOT EXISTS (SELECT 1 FROM survey_responses WHERE survey_id = ?)"),
            (json.dumps(definition, ensure_ascii=False), status, now_utc(), survey_id, survey_id),
        )
        return cursor.rowcount == 1


def update_survey(survey_id, column, value):
    assert column in ("status", "target")
    with connect_db() as conn:
        conn.execute(sql(f"UPDATE surveys SET {column} = ?, updated_at = ? WHERE id = ?"),
                     (value, now_utc(), survey_id))


def delete_unused_survey(survey_id):
    """Only a questionnaire without answers can be deleted, so data is never lost here."""
    unused = "NOT EXISTS (SELECT 1 FROM survey_responses WHERE survey_id = ?)"
    with connect_db() as conn:
        conn.execute(sql(f"DELETE FROM survey_codes WHERE survey_id = ? AND {unused}"), (survey_id, survey_id))
        cursor = conn.execute(sql(f"DELETE FROM surveys WHERE id = ? AND {unused}"), (survey_id, survey_id))
        return cursor.rowcount == 1


# ---------------- participation codes ----------------
def codes_needed(survey_id):
    with connect_db() as conn:
        return conn.execute(sql("SELECT 1 FROM survey_codes WHERE survey_id = ? LIMIT 1"),
                            (survey_id,)).fetchone() is not None


def code_is_valid(survey_id, code):
    with connect_db() as conn:
        return conn.execute(sql("SELECT 1 FROM survey_codes WHERE survey_id = ? AND code_hash = ?"),
                            (survey_id, digest(code))).fetchone() is not None


def add_codes(survey_id, count):
    alphabet = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"
    codes = ["".join(secrets.choice(alphabet) for _ in range(8)) for _ in range(count)]
    with connect_db() as conn:
        for start in range(0, len(codes), 400):  # in groups, because a cloud database is slow one by one
            group = codes[start:start + 400]
            conn.execute(
                sql("INSERT INTO survey_codes (survey_id, code_hash) VALUES "
                    + ", ".join("(?, ?)" for _ in group) + " ON CONFLICT DO NOTHING"),
                [value for code in group for value in (survey_id, digest(code))])
    return codes


def remove_codes(survey_id):
    with connect_db() as conn:
        conn.execute(sql("DELETE FROM survey_codes WHERE survey_id = ?"), (survey_id,))


# ---------------- answers ----------------
def exists(survey_id, column, value):
    assert column in ("submission_id", "device_hash", "code_hash")
    with connect_db() as conn:
        return conn.execute(
            sql(f"SELECT 1 FROM survey_responses WHERE survey_id = ? AND {column} = ?"), (survey_id, value)
        ).fetchone() is not None


def count_responses(survey_id):
    with connect_db() as conn:
        return conn.execute(sql("SELECT COUNT(*) FROM survey_responses WHERE survey_id = ?"),
                            (survey_id,)).fetchone()[0]


def save_response(survey_id, answers, submission_id, device_hash=None, code_hash=None):
    try:
        with connect_db() as conn:
            conn.execute(
                sql("INSERT INTO survey_responses (survey_id, submitted_at, answers_json, submission_id, "
                    "device_hash, code_hash) VALUES (?, ?, ?, ?, ?, ?)"),
                (survey_id, now_utc(), json.dumps(answers, ensure_ascii=False),
                 submission_id, device_hash, code_hash),
            )
    except integrity_errors() as error:
        if exists(survey_id, "submission_id", submission_id):
            return  # the same form was sent twice; it is already saved
        if (device_hash and exists(survey_id, "device_hash", device_hash)) or (
            code_hash and exists(survey_id, "code_hash", code_hash)
        ):
            raise DuplicateSubmission from error
        raise


def scale_groups(definition):
    """{section: [codes]} for the sections that contain scale questions."""
    groups = {}
    for q in definition["questions"]:
        if q["type"] == SCALE:
            groups.setdefault(q["section"], []).append(q["code"])
    return groups


def mean_columns(definition):
    """{section: name of its average-score column}, always unique."""
    names, used = {}, {q["code"].lower() for q in definition["questions"]} | RESERVED_CODES
    for section in scale_groups(definition):
        base = re.sub(r"\s+", "_", section) + "_Mean"
        name, number = base, 2
        while name.lower() in used:
            name, number = f"{base}_{number}", number + 1
        used.add(name.lower())
        names[section] = name
    return names


def load_responses(survey):
    """One row per respondent. Scale answers become numbers (reverse items are already flipped)."""
    definition = survey["definition"]
    with connect_db() as conn:
        rows = conn.execute(
            sql("SELECT id, submitted_at, answers_json FROM survey_responses WHERE survey_id = ? ORDER BY id DESC"),
            (survey["id"],),
        ).fetchall()
    frame = pd.DataFrame(rows, columns=["id", "submitted_at", "answers_json"])
    if frame.empty:
        return frame.drop(columns=["answers_json"])

    raw = [json.loads(text) for text in frame.pop("answers_json")]
    local = pd.to_datetime(frame["submitted_at"], utc=True).dt.tz_convert(local_zone()[0])
    frame["submitted_at_local"] = local.dt.strftime("%Y-%m-%d %H:%M:%S")
    frame["consent"] = "Yes"
    columns = {}
    for q in definition["questions"]:
        values = [answers.get(q["code"]) for answers in raw]
        if q["type"] == SCALE:
            numbers = {label: n for n, label in enumerate(q["options"], start=1)}
            if q["reverse"]:
                numbers = {label: len(q["options"]) + 1 - n for label, n in numbers.items()}
            values = pd.Series([numbers.get(v, np.nan) for v in values], dtype="float")
        elif q["type"] == NUMBER:
            values = pd.Series([np.nan if v is None else v for v in values], dtype="float")
        elif q["type"] == MULTI:
            values = pd.Series(["; ".join(v) if v else None for v in values], dtype="object")
        else:
            values = pd.Series(values, dtype="object")
        columns[q["code"]] = values
    frame = pd.concat([frame, pd.DataFrame(columns)], axis=1)
    names, groups = mean_columns(definition), scale_groups(definition)
    means = {names[section]: frame[codes].mean(axis=1) for section, codes in groups.items()}
    return pd.concat([frame, pd.DataFrame(means, index=frame.index)], axis=1)


# ------------------------------------------------------------
# Reading an uploaded questionnaire
# ------------------------------------------------------------
class QuestionnaireError(Exception):
    """A problem the researcher can fix; the message is shown to them."""


UPLOAD_TYPES = ["docx", "xlsx", "csv", "pdf", "txt"]
TEMPLATE_COLUMNS = ["Section", "Code", "Question", "Type", "Options", "Required", "Reverse"]
HEADER_NAMES = {
    "Section": ["section", "variable", "construct", "dimension", "factor", "category", "部分", "维度", "变量"],
    "Code": ["code", "item code", "variable code", "编码", "代码"],
    "Question": ["question", "questions", "question text", "statement", "statements", "item", "items",
                 "题目", "问题", "题项"],
    "Type": ["type", "question type", "answer type", "response type", "题型", "类型"],
    "Options": ["options", "option", "choices", "answers", "answer options", "answer choices",
                "response options", "scale", "选项"],
    "Required": ["required", "mandatory", "必填"],
    "Reverse": ["reverse", "reversed", "reverse scored", "reverse coded", "反向", "反向计分"],
}
TYPE_WORDS = {
    SCALE: ["scale", "likert", "likert scale", "rating", "rating scale", "matrix", "量表", "量表题"],
    CHOICE: ["single choice", "single", "choice", "radio", "dropdown", "select one", "multiple choice (one answer)",
             "yes/no", "单选", "单选题"],
    MULTI: ["multiple choice", "multi", "multiple", "multiple select", "multi select", "multi-select", "checkbox",
            "checkboxes", "select all", "select all that apply", "多选", "多选题"],
    TEXT: ["text", "open", "open ended", "open-ended", "open text", "short answer", "long answer", "paragraph",
           "填空", "填空题", "简答", "简答题"],
    NUMBER: ["number", "numeric", "integer", "数字"],
}
ABBREVIATIONS = {
    "SD": "Strongly disagree", "D": "Disagree", "N": "Neutral", "U": "Undecided", "A": "Agree", "SA": "Strongly agree",
}
# Longest first, so "strongly disagree" is found before "disagree".
SCALE_LABELS = [
    "neither agree nor disagree", "neither satisfied nor dissatisfied", "neither likely nor unlikely",
    "completely disagree", "completely agree", "strongly disagree", "strongly agree", "somewhat disagree",
    "somewhat agree", "slightly disagree", "slightly agree", "totally disagree", "totally agree",
    "very dissatisfied", "very satisfied", "very unlikely", "very likely", "extremely likely", "extremely unlikely",
    "not at all important", "slightly important", "moderately important", "very important", "extremely important",
    "very unimportant", "dissatisfied", "satisfied", "unimportant", "important", "unlikely", "likely",
    "disagree", "agree", "undecided", "uncertain", "not sure", "neutral",
    "非常不同意", "比较不同意", "比较同意", "非常同意", "完全不同意", "完全同意", "不同意", "同意",
    "非常不满意", "非常满意", "不满意", "满意", "不确定", "中立", "一般",
]
SCALE_PATTERN = re.compile("|".join(
    rf"\b{re.escape(w)}\b" if w.isascii() else re.escape(w) for w in SCALE_LABELS), re.I)
POSITIVE_END = re.compile(r"(strongly|completely|totally|very|extremely)\s+(agree|satisf|likely|important)|"
                          r"(非常|完全)(同意|满意)", re.I)
MULTI_HINT = re.compile(r"(select|tick|check|choose|mark)\s+(all|any|more than one)|all that apply|"
                        r"multiple (answers|responses|choices)|多选", re.I)
# An option such as "No (if No, please exit the survey)" ends the questionnaire.
EXIT_HINT = re.compile(r"\b(exit|end|stop|leave|quit|terminate|discontinue)\b.*\b(survey|questionnaire|here)\b|"
                       r"(终止|结束|退出|停止).{0,4}(问卷|作答|答题|调查)", re.I)
GRID_HEADINGS = {"no", "s/n", "sn", "#", "code", "序号", *HEADER_NAMES["Question"]}
BOX = "□☐☑☒○◯◌◻❑❏⬜"
BULLETS = "•▪·‣∙◦●▢*–-"


def clean(value):
    """One line of plain text: no control characters, no repeated spaces."""
    if value is None or (isinstance(value, float) and np.isnan(value)) or value is pd.NA:
        return ""
    text = "".join(ch if ch.isprintable() else " " for ch in str(value).replace("\u200b", ""))
    return re.sub(r"\s+", " ", text).strip()


def split_options(value):
    """'A | B | C' is the normal form; new lines, semicolons and commas are also understood."""
    text = "" if value is None or value is pd.NA else str(value)
    for pattern in (r"\|", r"[\r\n]+", r"[;；]", r"[，、]|,(?!\d)"):
        if re.search(pattern, text.strip()):
            parts = re.split(pattern, text)
            break
    else:
        parts = [text]
    return [part for part in map(clean, parts) if part]


def looks_like_scale(options):
    """True for agreement, satisfaction, importance or likelihood answers, and for 1-2-3-4-5."""
    if len(options) < 3:
        return False
    digits = [int(o) for o in options if re.fullmatch(r"\d{1,2}", o)]
    if len(digits) == len(options):
        return digits == list(range(digits[0], digits[0] + len(digits)))
    return all(SCALE_PATTERN.search(o) and len(o) < 45 for o in options)


def scale_from_text(line):
    """Find an answer scale announced in a sentence or a table heading, or return None."""
    pairs = re.findall(r"(\d{1,2})\s*[=＝:：–—-]\s*([^\d=＝,;，；|()（）]+)", line)
    if len(pairs) >= 3 and int(pairs[0][0]) > int(pairs[-1][0]):
        pairs.reverse()  # written from 5 down to 1
    numbers = [int(n) for n, _ in pairs]
    if len(pairs) >= 3 and numbers == list(range(numbers[0], numbers[0] + len(pairs))) and numbers[0] in (0, 1):
        labels = [re.sub(r"\s+and$", "", clean(label), flags=re.I).strip(" .、。") for _, label in pairs]
        if all(labels) and len(set(labels)) == len(labels):
            return labels
    pairs = re.findall(r"\b(SD|SA|D|N|U|A)\s*[=＝:：–—-]\s*([^=＝,;，；|()（）]+)", line)
    if len(pairs) >= 3:
        return [ABBREVIATIONS[short] for short, _ in pairs]
    ends = re.search(r"\b1\s*[=(（:]?\s*([^\d)）]{3,40}?)\s*[)）]?\s*(?:to|-|–|—|至|到)\s*(\d{1,2})\s*[=(（:]?\s*"
                     r"([^\d)）.,;。]{3,40})", line)
    if ends and 3 <= int(ends.group(2)) <= 10:
        low, top, high = clean(ends.group(1)), int(ends.group(2)), clean(ends.group(3))
        if top == 5 and low.lower() == "strongly disagree" and high.lower() == "strongly agree":
            return list(LIKERT)
        return [f"1 – {low}", *map(str, range(2, top)), f"{top} – {high}"]
    found = [clean(m).capitalize() for m in SCALE_PATTERN.findall(line)]
    rest = SCALE_PATTERN.sub(" ", line)
    rest = re.sub(r"\b(no|s/?n|statements?|items?|questions?|code)\b|序号|题目|题项|[\W\d_]", "", rest, flags=re.I)
    if len(found) >= 3 and len(set(found)) == len(found) and not rest:
        return found
    short = re.sub(r"\b(no|s/?n|statements?|items?|questions?|code)\b\.?", " ", line, flags=re.I).split()
    if len(short) >= 4 and set(short) <= set(ABBREVIATIONS) and len(set(short)) == len(short):
        return [ABBREVIATIONS[s] for s in short]
    low = line.lower()
    if "strongly disagree" in low and "strongly agree" in low:
        return list(LIKERT)
    return None


# ---------------- spreadsheets ----------------
def header_map(cells):
    """{template column: position} when this row is a heading row, else None."""
    found = {}
    for position, cell in enumerate(cells):
        name = re.sub(r"[_\s]+", " ", re.sub(r"[*:：?？]|\(.*?\)", "", clean(cell))).strip().lower()
        for column, names in HEADER_NAMES.items():
            if name in names and column not in found:
                found[column] = position
                break
    return found if "Question" in found else None


def read_type(value):
    word = clean(value).lower()
    for kind, words in TYPE_WORDS.items():
        if word == kind.lower() or word in words:
            return kind
    return None


def yes(value, default):
    word = clean(value).lower()
    if word in ("yes", "y", "true", "1", "1.0", "x", "✓", "是"):
        return True
    if word in ("no", "n", "false", "0", "0.0", "否"):
        return False
    return default


def rows_to_questions(rows, columns, notes, section=""):
    """Rows of a table whose columns are Section / Code / Question / Type / Options / ..."""
    questions = []
    for row in rows:
        def cell(name):
            position = columns.get(name)
            return row[position] if position is not None and position < len(row) else ""

        section = clean(cell("Section")) or section  # a blank cell continues the section above
        text = clean(cell("Question"))
        if not text:
            continue
        options, kind = split_options(cell("Options")), read_type(cell("Type"))
        if len(options) == 1:
            options = scale_from_text(options[0]) or options
        if clean(cell("Type")) and kind is None:
            notes.append(f'Type "{clean(cell("Type"))}" was not recognised for: {text[:60]}')
        # In everyday use "multiple choice" often means pick one, so say what was assumed.
        if kind == MULTI and clean(cell("Type")).lower() == "multiple choice":
            note = "Multiple choice questions let people pick several answers. If only one is allowed, choose Single choice."
            if note not in notes:
                notes.append(note)
        question = make_question(text, section or "Questions", clean(cell("Code")), kind, options)
        settle_type(question, None, notes)
        question["required"] = yes(cell("Required"), question["type"] != TEXT)
        question["reverse"] = question["type"] == SCALE and yes(cell("Reverse"), False)
        questions.append(question)
    return questions


def settle_type(question, scale, notes):
    """Decide the type and options that the file did not state."""
    text, options = question["text"], question["options"]
    statement = not re.search(r"[?？:：]$", text) and (text.endswith((".", "。")) or len(text.split()) >= 4)
    if question["type"] is None:
        if MULTI_HINT.search(text) and options:
            question["type"] = MULTI
        elif options:
            question["type"] = SCALE if looks_like_scale(options) or options == scale else CHOICE
        elif scale:
            question["type"], question["options"] = SCALE, list(scale)
        elif statement:
            question["type"], question["options"] = SCALE, list(LIKERT)
            notes.append(f"No answers found, so the 5-point agreement scale was assumed: {text[:60]}")
        else:
            question["type"] = TEXT
    elif question["type"] == SCALE and not options:
        question["options"] = list(scale or LIKERT)
    if question["type"] == SCALE and question["options"] and POSITIVE_END.search(question["options"][0]) \
            and not re.search(r"dis|un|不", question["options"][0], re.I):
        note = f'The scale starting with "{question["options"][0]}" scores that answer as 1. ' \
               "Reverse the order of its options if a higher score should mean more agreement."
        if note not in notes:
            notes.append(note)


def read_table_rows(sheets, notes):
    """Questions from every sheet that has a heading row."""
    questions = []
    for rows in sheets:
        for number, row in enumerate(rows[:15]):
            columns = header_map(row)
            if columns and (not questions or len(columns) > 1):  # one match alone may be a notes sheet
                questions += rows_to_questions(rows[number + 1:], columns, notes)
                break
    if questions:
        return questions
    raise QuestionnaireError(
        "No column named Question was found. Download the Excel template and copy your questions into it.")


def decode(data):
    for encoding in ("utf-8-sig", "utf-16" if data[:2] in (b"\xff\xfe", b"\xfe\xff") else "gb18030", "latin-1"):
        try:
            return data.decode(encoding)
        except UnicodeError:
            continue
    raise QuestionnaireError("The text in this file could not be read. Save it as UTF-8 and try again.")


# ---------------- Word, PDF and plain text ----------------
def docx_blocks(data):
    """Paragraphs and tables in reading order, with Word's automatic numbering made visible.

    A .docx file is a zip of XML files, so it is read directly and needs no extra package.
    """
    if data[:4] == b"\xd0\xcf\x11\xe0":
        raise QuestionnaireError("This Word file is password-protected or in the old .doc format. "
                                 "Remove the password or save it as .docx, then upload it again.")
    if not zipfile.is_zipfile(BytesIO(data)):
        raise QuestionnaireError("This is not a real .docx file. Open it in Word, choose Save As > Word Document (.docx), "
                                 "and upload the new file.")
    package = zipfile.ZipFile(BytesIO(data))
    names = package.namelist()

    def load(ending):
        found = [n for n in names if re.fullmatch(rf"word/{ending}\d*\.xml", n)]
        if not found:
            return None
        root = ElementTree.fromstring(package.read(found[0]))
        for node in root.iter():  # drop namespaces, which differ between kinds of .docx
            node.tag = node.tag.rpartition("}")[2]
            node.attrib = {name.rpartition("}")[2]: value for name, value in node.attrib.items()}
        return root

    document = load("document")
    body = document.find("body") if document is not None else None
    if body is None:
        raise QuestionnaireError("No text was found in this Word file. Save it again in Word and retry.")
    empty = ElementTree.Element("empty")
    styles_xml, numbering = load("styles"), load("numbering")
    styles = {x.get("styleId"): x for x in (styles_xml if styles_xml is not None else empty).findall("style")}
    numbering = numbering if numbering is not None else empty

    def value(parent, path):
        node = parent.find(path) if parent is not None else None
        return node.get("val") if node is not None else None

    abstract, formats = {x.get("abstractNumId"): x for x in numbering.findall("abstractNum")}, {}
    for num in numbering.findall("num"):
        source = abstract.get(value(num, "abstractNumId"))
        for level in source.findall("lvl") if source is not None else []:
            formats[num.get("numId"), level.get("ilvl")] = value(level, "numFmt") or ""

    def list_format(paragraph):
        """(number format, depth, style name)"""
        style_id = value(paragraph, "pPr/pStyle")
        name = (value(styles.get(style_id), "name") or style_id or "").lower()
        places, seen = [paragraph], set()
        while style_id in styles and style_id not in seen:
            seen.add(style_id)
            places.append(styles[style_id])
            style_id = value(styles[style_id], "basedOn")
        for place in places:
            number = value(place, "pPr/numPr/numId")
            if number is not None:
                depth = value(place, "pPr/numPr/ilvl") or "0"
                return formats.get((number, depth), ""), depth, name
        return "", "0", name

    def text_of(element):
        parts = []

        def visit(node):
            for child in node:
                if child.tag == "t":
                    parts.append(child.text or "")
                elif child.tag == "tab" and node.tag == "r":  # a typed tab, not a tab-stop setting
                    parts.append("\t")
                elif child.tag == "sym":
                    parts.append("□")
                elif child.tag in ("br", "cr"):
                    parts.append("\n")
                elif child.tag == "noBreakHyphen":
                    parts.append("-")
                elif child.tag not in ("Fallback", "pPr", "rPr", "del", "delText", "instrText"):
                    if child.tag == "p" and parts:
                        parts.append("\n")
                    visit(child)

        visit(element)
        return "".join(parts)

    def bold(paragraph):
        runs = [x for x in paragraph.iter("r") if text_of(x).strip()]
        flags = [x.find("rPr/b") for x in runs]
        return bool(runs) and all(f is not None and f.get("val") not in ("0", "false", "off") for f in flags)

    def inside(parent, tag):
        """Rows or cells, including those wrapped in a content control."""
        for child in parent:
            if child.tag == tag:
                yield child
            elif child.tag in ("sdt", "sdtContent", "ins", "customXml"):
                yield from inside(child, tag)

    def whole(text):
        return int(text) if text and text.isdigit() else 0

    def walk(parent):
        for child in parent:
            if child.tag == "tbl":
                table = []
                for row in inside(child, "tr"):
                    cells = [""] * min(whole(value(row, "trPr/gridBefore")), 50)
                    for cell in inside(row, "tc"):
                        merge = cell.find("tcPr/vMerge")
                        below = merge is not None and merge.get("val") != "restart"
                        span = min(max(whole(value(cell, "tcPr/gridSpan")), 1), 50)
                        cells += ["" if below else text_of(cell).strip()] * span
                    table.append(cells)
                yield "table", table
            elif child.tag == "p":
                fmt, depth, name = list_format(child)
                kind = "title" if name == "title" else "heading" if name.startswith("heading") else \
                    "bold" if bold(child) else "line"
                for number, line in enumerate(text_of(child).split("\n")):
                    if number == 0 and line.strip() and kind != "heading":
                        if fmt in ("upperLetter", "lowerLetter", "lowerRoman"):
                            line = "§L " + line
                        elif fmt == "bullet":
                            line = "• " + line
                        elif fmt and fmt != "none":
                            line = f"§N{depth if depth.isdigit() else 0} " + line
                    yield kind, line
            elif child.tag in ("sdt", "sdtContent", "ins", "customXml"):
                yield from walk(child)

    return list(walk(body))


def pdf_blocks(data):
    import pdfplumber

    blocks, letters = [], 0
    with pdfplumber.open(BytesIO(data)) as pdf:
        for page in pdf.pages[:100]:
            letters += len(page.chars)
            tables = [t for t in page.find_tables() if len(t.rows) > 1 and len(t.rows[0].cells) > 1]
            boxes = [t.bbox for t in tables]

            def outside(obj, boxes=boxes):
                middle = (obj["top"] + obj["bottom"]) / 2
                return not any(x0 <= obj["x0"] <= x1 and top <= middle <= bottom for x0, top, x1, bottom in boxes)

            sizes = [round(c["size"], 1) for c in page.chars]
            normal = max(set(sizes), key=sizes.count) if sizes else 0
            parts, last = [], None
            for line in page.filter(outside).extract_text_lines(return_chars=True):
                text, size = line["text"].strip(), round(line["chars"][0]["size"], 1)
                if re.fullmatch(r"(page\s*)?\d+(\s*(of|/)\s*\d+)?", text, re.I):
                    continue
                kind = "heading" if size > normal * 1.12 else "line"
                if kind == "heading" and last and last[:2] == (kind, size) and line["top"] - last[2] < size:
                    parts[-1] = (*parts[-1][:2], parts[-1][2] + " " + text)  # a heading that wraps
                else:
                    first = kind == "heading" and not blocks and not any(p[1] != "line" for p in parts)
                    parts.append((line["top"], "title" if first and not re.match(r"section|part", text, re.I) else kind, text))
                last = (kind, size, line["bottom"])
            parts += [(t.bbox[1], "table", [[cell or "" for cell in row] for row in t.extract()]) for t in tables]
            blocks += [(kind, content) for _, kind, content in sorted(parts, key=lambda p: p[0])]
    if not letters:
        raise QuestionnaireError(
            "This PDF has no readable text; it is probably a scan. Upload the Word version or use the Excel template.")
    return join_wrapped_scales(blocks)


def join_wrapped_scales(blocks):
    """'1 = Strongly disagree, 2 = Disagree,' may continue on the next line."""
    joined = []
    for kind, content in blocks:
        previous = joined[-1][1] if joined and joined[-1][0] == kind == "line" else ""
        if len(re.findall(r"\d\s*[=＝]", previous)) >= 2 and (
                re.search(r"\d\s*[=＝]", content) or SCALE_PATTERN.match(content.strip())):
            joined[-1] = (kind, f"{previous} {content}")
        else:
            joined.append((kind, content))
    return joined


def is_mark(cell):
    """An answer cell in a grid: empty, a tick box, or a number to circle."""
    return re.fullmatch(rf"[\s{BOX}{re.escape(BULLETS)}_]*|\d{{1,2}}|[\[(（]\s*[\])）]", cell.strip()) is not None


class DocumentReader:
    """Turns lines and tables into questions, and remembers what it could not place."""

    SECTION = re.compile(r"^(section|part)\s+([A-Z0-9]{1,4})\b\s*[.:：)\-–—]*\s*(.*)$", re.I)
    SECTION_CN = re.compile(r"^(?:第[一二三四五六七八九十]+部分|[一二三四五六七八九十]+\s*[、.．])\s*[:：]?\s*(.*)$")
    ROMAN = re.compile(r"^(?:II|III|IV|VI{0,3}|IX|I|X)[.)]\s+(.+)$")
    CODE = re.compile(r"^([A-Z]{1,5}\d{1,3})\s*[.):：、]?\s+(\S.*)$")
    NUMBER = re.compile(r"^(?:Q(?:uestion)?\s*(\d{1,3})\s*[.):：、．]?\s*|(\d{1,3}(?:\.\d{1,2})*)\s*[.)、．](?!\d)\s*"
                        r"|(\d{1,2}(?:\.\d{1,2})+)\s+)(\S.*)$", re.I)
    BRACKETED = re.compile(r"^[(（](\d{1,2})[)）]\s*(\S.*)$")
    LETTER = re.compile(r"^[(（]?([A-Za-z])[.)、．）]\s*(\S.*)$")

    def __init__(self, notes):
        self.notes, self.skipped, self.questions = notes, [], []
        self.title, self.intro, self.instructions = "", [], {}
        self.section, self.scale, self.scale_section, self.grid_labels = "", None, None, []
        self.current, self.style, self.pending = None, "", None

    # ---- building blocks ----
    def start_section(self, name):
        self.current = None
        name = clean(name).strip(" :：")
        if name:
            self.section = name
            scale = scale_from_text(name)
            if scale:
                self.set_scale(scale)

    def set_scale(self, scale):
        self.scale, self.scale_section = scale, self.section

    def add_question(self, text, code="", style=""):
        text = clean(text)
        inline = self.options_in(text)
        options = []
        if inline and inline[0]:
            text, options = inline
        blank = re.search(r"[_＿]{3,}|\.{6,}|…{2,}", text)
        text = re.sub(r"[_＿]{3,}|\.{6,}|…{2,}", " ", text)
        boxes = re.search(rf"((?:\s*[{BOX}]){{3,}})\s*$", text)
        digits = re.search(r"((?:\s+\d{1,2}){3,})\s*$", text)
        text = re.sub(r"\s*[(（]\s*[)）]\s*([。.]?)$", r"\1", text)
        scale = None
        if boxes or digits:
            marks = (boxes or digits).group(1)
            text = text[:(boxes or digits).start()]
            count = len(re.sub(r"\s", "", marks)) if boxes else len(marks.split())
            labels = [str(n) for n in range(1, count + 1)] if boxes else marks.split()
            if looks_like_scale(labels):
                scale = self.scale if self.scale and len(self.scale) == count else labels
        text = clean(re.sub(rf"[{BOX}]", " ", text))
        if not text:
            return
        self.current = make_question(text, self.section or "Questions", code, None, options)
        self.current["_scale"], self.current["_blank"] = scale, bool(blank)
        self.current["_open"] = not options and not scale
        self.current["_closed"] = bool(blank)
        self.style = style
        self.questions.append(self.current)

    @staticmethod
    def options_in(line):
        """(text before, options) when several options stand on one line, else None."""
        parts = re.split(rf"[{BOX}]", line)
        labels = [clean(re.sub(r"[_＿]{3,}", "", p)) for p in parts[1:]]
        if len(labels) >= 2 and all(labels):
            return clean(parts[0]), labels
        for pattern in (r"(?:^|\s)([A-H])[.)、．]\s*", r"(?:^|\s)[(（]([a-h])[)）]\s*", r"(?:^|\s)([a-h])[)]\s*"):
            marks = list(re.finditer(pattern, line))
            letters = "".join(m.group(1) for m in marks).upper()
            if len(marks) >= 2 and letters == "ABCDEFGH"[:len(marks)]:
                ends = [m.start() for m in marks[1:]] + [len(line)]
                labels = [clean(line[m.end():end]) for m, end in zip(marks, ends)]
                if all(labels):
                    return clean(line[:marks[0].start()]), labels
        return None

    def unplaced(self, line):
        """Keep a line that fits nowhere yet; it is a question if answer options follow it."""
        if not self.section:
            place = self.skipped if self.questions else self.intro
        elif any(q["section"] == self.section for q in self.questions):
            place = self.skipped
        else:  # text between a heading and its first question
            place = self.instructions.setdefault(self.section, [])
        place.append(line)
        self.pending = (place, line)

    def use_pending(self, pending):
        if pending and pending[0] and pending[0][-1] is pending[1]:  # not used already
            pending[0].pop()
            self.add_question(pending[1])

    def add_options(self, labels):
        for label in labels:
            label = clean(re.sub(r"[_＿]{3,}|\.{6,}", "", label)).rstrip(":：")
            if label and label not in self.current["options"]:
                self.current["options"].append(label)
        self.current["_open"], self.current["_closed"] = False, False

    # ---- one line ----
    def line(self, kind, raw):
        raw = re.sub(r"[\[(（]\s*[\])）](?=\s*\S)", "□", raw)
        columns = [clean(p) for p in re.split(r"\t+|\s{3,}", raw.strip()) if clean(p)]
        line = clean(raw)
        if not line:
            if self.current:
                self.current["_open"], self.current["_closed"] = False, True
            return
        pending, self.pending = self.pending, None
        if kind == "title" or (not self.title and not self.questions and not self.section
                               and kind in ("heading", "bold", "line") and not self.is_marked(line)
                               and len(line) <= 200):
            if not self.title:
                self.title = line
            else:
                self.intro.append(line)
            return
        if kind == "heading":
            self.start_section(re.sub(r"^(?:[A-Z]|[IVX]+|\d{1,2})[.)]\s+", "", self.section_name(line) or line))
            return
        section = self.section_name(line)
        if section is not None:
            self.start_section(section)
            return
        automatic = re.match(r"§N(\d) (.*)$", line)
        if automatic:
            depth, text = automatic.groups()
            deeper = self.current and self.style.startswith("auto") and depth > self.style[4:]
            if deeper and len(text.split()) < 4 and not self.ended(text):
                self.add_options([text])
            else:
                self.add_question(text, style="auto" + depth)
            return
        if line.startswith("§L "):
            if kind == "bold":
                self.start_section(line[3:])
                return
            self.use_pending(pending)
            self.add_options([line[3:]]) if self.current else self.add_question(line[3:])
            return

        coded = self.CODE.match(line)
        if coded:
            self.add_question(coded.group(2), coded.group(1), "code")
            return
        numbered = self.NUMBER.match(line)
        if numbered and not scale_from_text(line):
            number = numbered.group(1) or numbered.group(2) or numbered.group(3)
            style = re.sub(r"[\dQq]", "", line[:numbered.start(4)]).strip() + "."
            follows = self.current and number.isdigit() and int(number) == len(self.current["options"]) + 1
            if follows and style != self.style and self.style and not self.style.startswith("auto"):
                self.add_options([numbered.group(4)])  # "1) Male" under a question numbered "1."
            else:
                self.add_question(numbered.group(4), style=style)
            return
        bracketed = self.BRACKETED.match(line)
        if bracketed:
            if self.current and self.style != "()" and int(bracketed.group(1)) == len(self.current["options"]) + 1:
                self.add_options([bracketed.group(2)])
            else:
                self.add_question(bracketed.group(2), style="()")
            return

        inline = self.options_in(line)
        if inline:
            before, labels = inline
            if self.current and self.current["_open"] and before and not self.ended(self.current["text"]):
                self.current["text"], before = clean(self.current["text"] + " " + before), ""
            if before:
                self.add_question(line)
                return
            self.use_pending(pending)
            if self.current:
                self.add_options(labels)
                return
        letter = self.LETTER.match(line)
        if letter and len(line) > 2:
            position = ord(letter.group(1).upper()) - 65
            if position == 0 and kind != "bold":
                self.use_pending(pending)
            if self.current and position == len(self.current["options"]) and kind != "bold":
                self.add_options([letter.group(2)])
            elif letter.group(1).isupper():
                self.start_section(letter.group(2))
            else:
                self.add_question(letter.group(2))
            return
        if line[0] in BOX + BULLETS and len(line) > 1:
            text = line.lstrip(BOX + BULLETS + " ")
            if not text:
                return
            self.use_pending(pending)
            if self.current and (line[0] in BOX or not self.current["_scale"]):
                self.add_options([text])
            else:
                self.add_question(text)
            return

        scale = scale_from_text(line)
        if scale:
            if self.current and not self.current["options"] and not self.current["_scale"] and len(line) < 120 \
                    and not re.search(r"\d\s*=", line) and len(SCALE_PATTERN.findall(line)) == len(scale):
                self.add_options(scale)
            else:
                self.current = None
                self.set_scale(scale)
            return
        if re.fullmatch(r"[_＿.…\s]{3,}", line):
            if self.current:
                self.current["_blank"], self.current["_open"], self.current["_closed"] = True, False, True
            return
        if len(columns) >= 3 and self.current and not self.current["options"] and all(len(c) < 40 for c in columns):
            self.add_options(columns)  # options typed on one line, separated by tabs
            return
        greeting = re.match(r"(dear|instructions?|introduction|please|note|thank)\b", line, re.I)
        if kind == "bold" and not greeting and len(line) <= 100 and not line.endswith(("?", "？", ".", "。")):
            self.start_section(line)
            return
        if self.current and self.current["_open"] and not self.ended(self.current["text"]) \
                and (len(self.current["text"]) >= 60 or line[0].islower()):
            self.current["text"] = clean(self.current["text"] + " " + line)  # a wrapped line
            return
        if self.current and self.current["options"] and line[0].islower():
            self.current["options"][-1] += " " + line
            return
        if line.endswith(("?", "？")) or re.search(r"[_＿]{3,}", line):
            self.add_question(line)
            return
        if self.current and not self.current["_closed"] and not self.current["_scale"] and not greeting \
                and len(line) <= 60 and not self.ended(line):
            self.add_options([line])  # an option typed without A, B, C or a tick box
            return
        if self.scale and self.section and not greeting and len(line.split()) >= 4 and not line.endswith(":"):
            self.add_question(line)  # an unnumbered statement under an answer scale
            return
        self.unplaced(line)

    @staticmethod
    def ended(text):
        return text.endswith((".", "?", "!", ":", "。", "？", "！", "：", ")", "）"))

    def section_name(self, line):
        match = self.SECTION.match(line)
        if match and (match.group(2).isupper() or match.group(2).isdigit()):
            return match.group(3) or f"{match.group(1).title()} {match.group(2)}"
        match = self.SECTION_CN.match(line) or self.ROMAN.match(line)
        return (match.group(1) or line) if match else None

    def is_marked(self, line):
        return line.startswith("§") or self.section_name(line) is not None or any(
            p.match(line) for p in (self.CODE, self.NUMBER, self.BRACKETED, self.LETTER)) or line[0] in BOX

    # ---- one table ----
    def table(self, rows):
        rows = [[clean(re.sub(r"[\[(（]\s*[\])）]", "□", c)) for c in row] for row in rows]
        rows = [row for row in rows if any(row)]
        if not rows:
            return
        columns = header_map(rows[0])
        if columns and ("Type" in columns or "Options" in columns):
            self.current = None
            self.questions += [{**q, "_scale": None, "_blank": False, "_open": False, "_closed": False}
                               for q in rows_to_questions(rows[1:], columns, self.notes, self.section)]
            return
        if self.grid(rows):
            return
        for row in rows:
            cells = [c for i, c in enumerate(row) if c and (i == 0 or c != row[i - 1])]
            if len(cells) == 2 and not self.options_in(cells[1]) and is_mark(cells[1]) is False \
                    and len(split_options(cells[1])) >= 2 and re.search(r"[|;；/]", cells[1]):
                self.add_question(cells[0])
                self.add_options(split_options(cells[1].replace(" / ", "|")))
            else:
                self.line("line", " ".join(cells))
        self.current = None

    def grid(self, rows):
        """A rating grid: statements on the left, one column for each answer."""
        width = max(map(len, rows))
        rows = [row + [""] * (width - len(row)) for row in rows]
        merged = [row[0] != "" and set(row) == {row[0]} for row in rows]
        alone = [row[0] != "" and not any(row[1:]) for row in rows]
        others = any(not merged[i] and not alone[i] for i in range(1, len(rows)))
        # A row with text only on the left is a sub-heading, unless it reads like a statement.
        single = [merged[i] or (alone[i] and others and len(row[0].split()) < 5 and not self.ended(row[0]))
                  for i, row in enumerate(rows)]
        body = [i for i, row in enumerate(rows) if not single[i]]
        header = None
        if body and not all(is_mark(c) for c in rows[body[0]][-3:]):
            header, body = body[0], body[1:]
            if body and not any(rows[body[0]][:1]) and not all(is_mark(c) for c in rows[body[0]][-3:]):
                return False
        elif body and all(is_mark(c) or c.lower().strip(" .") in GRID_HEADINGS for c in rows[body[0]]) \
                and all(rows[body[0]][-3:]):
            header, body = body[0], body[1:]  # a heading row such as: No | Statement | 1 | 2 | 3 | 4 | 5
        if not body:
            return False
        first = width
        while first > 1 and all(is_mark(rows[i][first - 1]) for i in body) \
                and (header is None or rows[header][first - 1]):
            first -= 1
        # The left side needs text; a narrow number column does not count as an answer.
        while first < width and not all(re.search(r"[^\W\d_]", " ".join(rows[i][:first])) for i in body):
            first += 1
        count = width - first
        if count < 2:
            return False
        if header is not None:
            labels = [re.sub(r"^\W*\d{1,2}\W+(?=\D)|\W+\d{1,2}\W*$", "", c).strip() or c for c in rows[header][first:]]
            labels = [ABBREVIATIONS.get(c, c) for c in labels]
            scores = [re.findall(r"\d+", c) for c in rows[header][first:]]
            if labels != rows[header][first:] and [s[-1:] for s in scores] == [[str(n)] for n in range(count, 0, -1)]:
                labels.reverse()  # printed as 5, 4, 3, 2, 1: keep the researcher's scores
        else:
            labels = rows[body[0]][first:]
        if all(re.fullmatch(r"\d{1,2}", c) for c in labels) and self.scale and len(self.scale) == count:
            labels = list(self.scale)
        if not all(labels) or len(set(labels)) != count:
            if self.scale and len(self.scale) == count:
                labels = list(self.scale)
            elif len(self.grid_labels) == count:
                labels = list(self.grid_labels)  # a grid that continues on the next page
            else:
                return False
        self.current, self.grid_labels = None, labels
        for i, row in enumerate(rows):
            if single[i] and i != header:
                if i > (header if header is not None else -1) or not self.section:
                    self.start_section(self.section_name(row[0]) or row[0])
            elif i in body:
                left = [c for c in row[:first] if c]
                code = left[0] if len(left) > 1 and re.fullmatch(r"[A-Za-z]{1,5}\d{1,3}", left[0]) else ""
                text = left[-1]
                coded = self.CODE.match(text)
                numbered = self.NUMBER.match(text)
                if coded:
                    code, text = coded.groups()
                elif numbered:
                    text = numbered.group(4)
                earlier = self.questions[-1] if self.questions else None
                if earlier and text[0].islower() and not code and len(left) == 1 and not self.ended(earlier["text"]) \
                        and earlier["options"] == labels:
                    earlier["text"] += " " + text  # a row cut in two by a page break
                    continue
                question = make_question(text, self.section or "Questions", code, SCALE, labels)
                if len(labels) == 2:
                    question["type"] = CHOICE
                self.questions.append({**question, "_scale": None, "_blank": False, "_open": False, "_closed": False})
        return True

    def finish(self):
        for q in self.questions:
            scale, blank = q.pop("_scale"), q.pop("_blank")
            q.pop("_open"), q.pop("_closed")
            if scale:
                q["type"], q["options"] = SCALE, list(scale)
            elif blank and not q["options"]:
                q["type"] = TEXT
            settle_type(q, q.pop("_section_scale"), self.notes)
            q["required"] = q["type"] != TEXT and q["required"]
        return self.questions


def read_document(blocks, notes):
    reader = DocumentReader(notes)
    for kind, content in blocks:
        before = len(reader.questions)
        if kind == "table":
            reader.table(content)
        else:
            reader.line(kind, content)
        for q in reader.questions[before:]:  # remember the scale in force where the question stood
            at_question = q["text"].endswith(("?", "？", ":", "："))
            same = q["section"] == (reader.scale_section or "Questions")
            q["_section_scale"] = reader.scale if not at_question or same else None
    return reader


def give_codes(questions):
    """Fill in missing or repeated codes, because each code becomes a data column."""
    used = {q["code"].lower() for q in questions if q["code"]} | RESERVED_CODES
    seen, number = set(RESERVED_CODES), 0
    for q in questions:
        q["code"] = re.sub(r"\W+", "_", q["code"]).strip("_")
        if not q["code"] or q["code"].lower() in seen:
            number += 1
            while f"q{number}" in used:
                number += 1
            q["code"] = f"Q{number}"
            used.add(q["code"].lower())
        seen.add(q["code"].lower())
    return questions


def read_questionnaire(filename, data):
    """Returns (definition, notes, skipped lines). Raises QuestionnaireError with a helpful message."""
    if len(data) > MAX_UPLOAD_BYTES:
        raise QuestionnaireError("This file is larger than 10 MB. Remove pictures from it and try again.")
    stem, _, kind = filename.rpartition(".")
    kind, notes, skipped, title, intro = kind.lower(), [], [], "", ""
    instructions = {}
    try:
        if kind in ("docx", "xlsx") and zipfile.is_zipfile(BytesIO(data)):
            # These are zip files: a tiny one can unpack to gigabytes and stop the app for everybody.
            if sum(item.file_size for item in zipfile.ZipFile(BytesIO(data)).infolist()) > MAX_UNPACKED_BYTES:
                raise QuestionnaireError("This file is too large once opened. Copy the questions into a new file.")
        if kind == "xlsx":
            import openpyxl

            book = openpyxl.load_workbook(BytesIO(data), data_only=True)
            sheets = [[list(row) for row in sheet.iter_rows(max_row=min(sheet.max_row, 5000), max_col=min(sheet.max_column, 50),
                                                              values_only=True)] for sheet in book.worksheets]
            questions = read_table_rows(sheets, notes)
        elif kind == "csv":
            text = decode(data)
            first = text.strip().splitlines()[0] if text.strip() else ""
            delimiter = max(",;\t", key=first.count)
            questions = read_table_rows([list(csv.reader(StringIO(text), delimiter=delimiter))], notes)
        elif kind in ("docx", "pdf", "txt"):
            blocks = docx_blocks(data) if kind == "docx" else pdf_blocks(data) if kind == "pdf" else \
                join_wrapped_scales([("line", line) for line in decode(data).splitlines()])
            reader = read_document(blocks, notes)
            questions = reader.finish()
            title, intro, skipped = reader.title, "\n\n".join(reader.intro), reader.skipped
            used = {q["section"] for q in questions}
            for section, lines in reader.instructions.items():
                if section in used and lines:
                    instructions[section] = " ".join(lines)
                else:
                    skipped = skipped + lines
        else:
            raise QuestionnaireError("Upload a Word (.docx), Excel (.xlsx), CSV, PDF or text file.")
    except QuestionnaireError:
        raise
    except ImportError as error:
        log.exception("A package is missing")
        raise QuestionnaireError(
            f"Your file is fine, but this app is missing the Python package {error.name or error}. "
            "The administrator must run: pip install -r requirements.txt, then restart the app.") from error
    except Exception as error:
        log.exception("Could not read an uploaded questionnaire")
        raise QuestionnaireError(
            f"This file could not be read ({type(error).__name__}: {clean(error)[:150]}). "
            "Save it again, or copy the questions into the Excel template.") from error
    if not questions:
        raise QuestionnaireError(
            "No questions were found in this file. Number the questions 1, 2, 3 and put each answer option "
            "on its own line, or use the Excel template.")
    title = title or clean(re.sub(r"[_-]+", " ", stem)) or "Research questionnaire"
    return {"title": title, "intro": intro, "instructions": instructions,
            "questions": give_codes(questions)}, notes, skipped


def template_xlsx():
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.worksheet.datavalidation import DataValidation

    agree = " | ".join(LIKERT)
    book = Workbook()
    sheet = book.active
    sheet.title = "Questionnaire"
    for row in [
        TEMPLATE_COLUMNS,
        ["Background", "gender", "What is your gender?", CHOICE, "Male | Female | Prefer not to say", "Yes", "No"],
        ["Background", "age", "How old are you?", NUMBER, "", "Yes", "No"],
        ["Background", "apps", "Which shopping apps do you use?", MULTI, "Taobao | JD | Pinduoduo | Other", "Yes", "No"],
        ["Customer Satisfaction", "CS1", "I am satisfied with the service.", SCALE, agree, "Yes", "No"],
        ["Customer Satisfaction", "CS2", "I often feel disappointed with the service.", SCALE, agree, "Yes", "Yes"],
        ["Comments", "comment", "What should be improved?", TEXT, "", "No", "No"],
    ]:
        sheet.append(row)
    for cell in sheet[1]:
        cell.font, cell.fill = Font(bold=True, color="FFFFFF"), PatternFill("solid", fgColor="1F4E78")
    for letter, width in zip("ABCDEFG", (24, 12, 52, 18, 60, 11, 11)):
        sheet.column_dimensions[letter].width = width
    for row in sheet.iter_rows():
        for cell in row:
            cell.alignment = Alignment(wrap_text=True, vertical="top")
    sheet.freeze_panes = "A2"
    for formula, cells in [(f'"{",".join(TYPES)}"', "D2:D1000"), ('"Yes,No"', "F2:G1000")]:
        rule = DataValidation(type="list", formula1=formula, allow_blank=True)
        sheet.add_data_validation(rule)
        rule.add(cells)
    guide = book.create_sheet("How to fill it in")
    for row in [
        ["Column", "What to write"],
        ["Section", "The heading shown above the questions. Scale questions in one section form one research variable "
                    "with its own average score and Cronbach's alpha."],
        ["Code", "A short name for the data column, such as CS1. Leave blank to have one made for you."],
        ["Question", "The question or statement. This is the only column you must fill in."],
        ["Type", "Scale, Single choice, Multiple choice, Text or Number."],
        ["Options", "Separate the answers with |. For a scale, write the lowest answer first; it is scored 1."],
        ["Required", "Yes if everyone must answer."],
        ["Reverse", "Yes for a scale item worded in the opposite direction. Its score is flipped for you."],
        ["", "Delete the example rows before you upload your own questionnaire."],
    ]:
        guide.append(row)
    guide.column_dimensions["A"].width, guide.column_dimensions["B"].width = 14, 100
    for cell in guide[1]:
        cell.font = Font(bold=True)
    for row in guide.iter_rows():
        row[1].alignment = Alignment(wrap_text=True, vertical="top")
    output = BytesIO()
    book.save(output)
    return output.getvalue()


# ---------------- the editable table ----------------
def questions_to_table(questions):
    return pd.DataFrame([{
        "Section": q["section"], "Code": q["code"], "Question": q["text"], "Type": q["type"],
        "Options": " | ".join(o.replace("|", "/") for o in q["options"]),
        "Required": bool(q["required"]), "Reverse": bool(q["reverse"]),
    } for q in questions], columns=TEMPLATE_COLUMNS)


def table_to_questions(table):
    """Returns (questions, problems). Publishing is allowed only when there are no problems."""
    questions, problems, section = [], [], ""
    for number, row in enumerate(table.to_dict("records"), start=1):
        text = clean(row["Question"])
        section = clean(row["Section"]) or section
        if not text:
            if clean(row["Code"]) or clean(row["Options"]):
                problems.append(f"Row {number}: the question text is missing.")
            continue
        kind = row["Type"] if row["Type"] in TYPES else None
        options = split_options(row["Options"]) if kind in WITH_OPTIONS else []
        if kind is None:
            problems.append(f"Row {number}: choose a type.")
        elif kind in WITH_OPTIONS and len(options) < 2:
            problems.append(f"Row {number}: a {kind.lower()} question needs at least two options, separated by |.")
        elif len(set(options)) != len(options):
            problems.append(f"Row {number}: the same option appears twice.")
        code = clean(row["Code"])
        if code and not re.fullmatch(r"[^\W\d]\w{0,39}", code):
            problems.append(f"Row {number}: the code must start with a letter and contain only letters, "
                            "numbers and _ (40 characters at most).")
        required, reverse = row["Required"], row["Reverse"]
        questions.append(make_question(
            text, section or "Questions", code, kind, options,
            True if required is None or pd.isna(required) else bool(required),
            kind == SCALE and reverse is not None and not pd.isna(reverse) and bool(reverse)))
    codes = [q["code"].lower() for q in questions if q["code"]]
    for code in sorted({c for c in codes if codes.count(c) > 1}):
        problems.append(f"The code {code.upper()} is used more than once.")
    for code in sorted(set(codes) & RESERVED_CODES):
        problems.append(f"The code {code} is used by the app itself. Choose another one.")
    if not questions:
        problems.append("Add at least one question.")
    if len(questions) > MAX_QUESTIONS:
        problems.append(f"A questionnaire can have at most {MAX_QUESTIONS} questions.")
    if not problems:
        give_codes(questions)
    return questions, problems


# ------------------------------------------------------------
# Statistics
# ------------------------------------------------------------
def cronbach_alpha(items):
    items = items.dropna()
    k = items.shape[1]
    if k < 2 or len(items) < 2:
        return np.nan
    total_variance = items.sum(axis=1).var(ddof=1)
    if total_variance == 0:
        return np.nan
    return k / (k - 1) * (1 - items.var(ddof=1).sum() / total_variance)


def reliability_tables(data, definition):
    scales, item_rows = [], []
    for section, codes in scale_groups(definition).items():
        block = data[codes].dropna()
        scales.append({"Scale": section, "Items": len(codes), "n": len(block),
                       "Cronbach's alpha": cronbach_alpha(block)})
        for code in codes:
            rest = block.drop(columns=code)
            total = rest.sum(axis=1)
            varies = len(block) > 1 and block[code].std() > 0 and total.std() > 0
            item_rows.append({
                "Scale": section, "Item": code,
                "Mean": block[code].mean(), "SD": block[code].std(),
                "Corrected item-total r": block[code].corr(total) if varies else np.nan,
                "Alpha if item deleted": cronbach_alpha(rest),
            })
    return pd.DataFrame(scales), pd.DataFrame(item_rows)


def frequency_table(data, definition):
    rows = []
    for q in definition["questions"]:
        if q["type"] not in (CHOICE, MULTI):
            continue
        answered = data[q["code"]].dropna()
        chosen = answered.map(lambda v: set(v.split("; "))) if q["type"] == MULTI else answered.map(lambda v: {v})
        for option in q["options"]:
            # An option may itself contain "; ", so compare it the way it was stored.
            parts = set(option.split("; ")) if q["type"] == MULTI else {option}
            count = int(sum(parts <= answers for answers in chosen))
            rows.append({"Question": q["code"], "Text": q["text"], "Answer": option, "Count": count,
                         "Percent": 100 * count / len(answered) if len(answered) else np.nan})
    return pd.DataFrame(rows, columns=["Question", "Text", "Answer", "Count", "Percent"])


def correlation_table(data, columns, method="pearson"):
    test = stats.pearsonr if method == "pearson" else stats.spearmanr
    rows = []
    for i, first in enumerate(columns):
        for second in columns[i + 1:]:
            pair = data[[first, second]].dropna()
            r = p = np.nan
            if len(pair) >= 3 and (pair.nunique() > 1).all():
                result = test(pair[first], pair[second])
                r, p = float(result[0]), float(result[1])
            rows.append({"Variable 1": first, "Variable 2": second, "n": len(pair), "r": r, "p": p})
    return pd.DataFrame(rows, columns=["Variable 1", "Variable 2", "n", "r", "p"])


def linear_regression(data, outcome, predictors):
    """Ordinary least squares. Returns (coefficients, fit) or raises ValueError."""
    block = data[[outcome, *predictors]].dropna()
    n, k = len(block), len(predictors)
    if n < k + 2:
        raise ValueError(f"Regression needs at least {k + 2} complete responses; there are {n}.")
    y = block[outcome].to_numpy(float)
    x = block[predictors].to_numpy(float)
    design = np.column_stack([np.ones(n), x])
    total_ss = ((y - y.mean()) ** 2).sum()
    if np.isclose(total_ss, 0):
        raise ValueError("Every response has the same outcome score, so there is nothing to explain.")
    if np.linalg.matrix_rank(design) < k + 1:
        raise ValueError("A predictor is constant or duplicates another predictor.")

    b, *_ = np.linalg.lstsq(design, y, rcond=None)
    residual_ss = ((y - design @ b) ** 2).sum()
    df_residual = n - k - 1
    error_variance = residual_ss / df_residual
    se = np.sqrt(np.diag(error_variance * np.linalg.inv(design.T @ design)))
    with np.errstate(divide="ignore", invalid="ignore"):
        t = b / se
        r_squared = 1 - residual_ss / total_ss
        f = (r_squared / k) / ((1 - r_squared) / df_residual)
        vif = np.diag(np.linalg.inv(np.atleast_2d(np.corrcoef(x, rowvar=False))))
    coefficients = pd.DataFrame({
        "Term": ["(Intercept)", *predictors],
        "B": b, "SE": se,
        "Beta": [np.nan, *(b[1:] * x.std(axis=0, ddof=1) / y.std(ddof=1))],
        "t": t,
        "p": 2 * stats.t.sf(np.abs(t), df_residual),
        "VIF": [np.nan, *vif],
    })
    fit = {
        "n": n, "R²": r_squared,
        "Adjusted R²": 1 - (1 - r_squared) * (n - 1) / df_residual,
        "F": f, "df1": k, "df2": df_residual,
        "p (model)": stats.f.sf(f, k, df_residual),
    }
    return coefficients, fit


# ------------------------------------------------------------
# QR code
# ------------------------------------------------------------
def qr_png(url, box=14, border=4):
    code = qrencoder.QRCode(None, qrencoder.QRErrorCorrectLevel.M)
    code.addData(qrencoder.QR8bitByte(url))
    code.make()
    count = code.getModuleCount()
    size = (count + 2 * border) * box
    image = Image.new("1", (size, size), 1)
    draw = ImageDraw.Draw(image)
    for row in range(count):
        for column in range(count):
            if code.isDark(row, column):
                x, y = (column + border) * box, (row + border) * box
                draw.rectangle([x, y, x + box - 1, y + box - 1], fill=0)
    output = BytesIO()
    image.save(output, format="PNG")
    return output.getvalue()


# ------------------------------------------------------------
# Accounts
# ------------------------------------------------------------
def hash_password(password, salt=None, rounds=600_000):
    salt = salt or secrets.token_hex(16)
    key = hashlib.pbkdf2_hmac("sha256", password.encode(), salt.encode(), rounds).hex()
    return f"pbkdf2_sha256${rounds}${salt}${key}"


def verify_password(password, stored):
    if stored.startswith("pbkdf2_sha256$"):
        try:
            _, rounds, salt, _ = stored.split("$")
            return hmac.compare_digest(hash_password(password, salt, int(rounds)), stored)
        except ValueError:
            return False
    return hmac.compare_digest(password.encode(), stored.encode())


def admin_accounts():
    users = setting("ADMIN_USERS", None)  # secrets table: username = "password hash"
    if users and not isinstance(users, str):
        return {str(name): str(value) for name, value in users.items()}
    password = str(setting("ADMIN_PASSWORD_HASH", "") or setting("ADMIN_PASSWORD", ""))
    return {str(setting("ADMIN_USERNAME", "admin")): password} if password else {}


def is_admin(user):
    return user in admin_accounts()


def researcher_hash(username):
    with connect_db() as conn:
        row = conn.execute(sql("SELECT password_hash FROM researchers WHERE username = ?"), (username,)).fetchone()
    return row[0] if row else None


def find_account(name):
    """(user name, stored password) or None. Administrators come from the app secrets."""
    accounts = admin_accounts()
    if name in accounts:
        return name, accounts[name]
    stored = researcher_hash(name.lower())
    return (name.lower(), stored) if stored else None


def create_researcher(username, password, repeat, code):
    """Returns (user name, "") or (None, what to fix)."""
    username = username.strip().lower()
    expected = str(setting("SIGNUP_CODE", "")).strip()
    if expected and not hmac.compare_digest(code.strip().encode(), expected.encode()):
        return None, "The sign-up code is not correct."
    if not re.fullmatch(r"[a-z0-9][a-z0-9_.-]{2,29}", username):
        return None, "Use 3 to 30 letters, numbers, dots, dashes or underscores for the username."
    if len(password) < MIN_PASSWORD or password != repeat:
        return None, f"The passwords must match and have at least {MIN_PASSWORD} characters."
    if username in {name.lower() for name in admin_accounts()} or researcher_hash(username):
        return None, "That username is taken. Choose another one."
    tracker = login_failures()
    with tracker["lock"]:
        now = time.time()
        recent = [t for t in tracker["times"].get(" signups", []) if now - t < 3600]
        if len(recent) >= MAX_SIGNUPS_PER_HOUR:
            return None, "Too many new accounts were created recently. Try again in an hour."
        tracker["times"][" signups"] = [*recent, now]
    try:
        with connect_db() as conn:
            conn.execute(sql("INSERT INTO researchers (username, password_hash, created_at) VALUES (?, ?, ?)"),
                         (username, hash_password(password), now_utc()))
    except integrity_errors():
        return None, "That username is taken. Choose another one."
    return username, ""


def set_password(username, password):
    with connect_db() as conn:
        conn.execute(sql("UPDATE researchers SET password_hash = ? WHERE username = ?"),
                     (hash_password(password), username))


@st.cache_resource
def login_failures():
    return {"lock": threading.Lock(), "times": {}}  # shared by all browser sessions


def attempt_login(username, password):
    """Returns (user name, "") or (None, message)."""
    account = find_account(username)
    key = account[0] if account else "?"
    tracker = login_failures()
    with tracker["lock"]:
        now = time.time()
        recent = [t for t in tracker["times"].get(key, []) if now - t < LOCKOUT_SECONDS]
        tracker["times"][key] = recent
        if len(recent) >= MAX_LOGIN_FAILURES:
            return None, "Too many failed attempts. Try again in 15 minutes."
        recent.append(now)  # count first, so parallel attempts cannot slip through
    if account and verify_password(password, account[1]):
        with tracker["lock"]:
            tracker["times"][key] = []
        return key, ""
    return None, "Incorrect username or password."


def sign_in(user):
    st.session_state["user"], st.session_state["user_seen"] = user, time.time()
    st.rerun()


def require_login():
    user = st.session_state.get("user")
    if user and time.time() - st.session_state.get("user_seen", 0) < SESSION_SECONDS:
        st.session_state["user_seen"] = time.time()
        return True
    if user:  # expired: nothing from this session may reach the next user
        st.session_state.clear()
        st.rerun()
    if not admin_accounts():
        st.warning("No administrator is set up, so nobody can see the results of the main survey. "
                   "Add ADMIN_PASSWORD_HASH to the app secrets.")
    st.write("Upload your research questionnaire, share its link, and analyse the answers.")
    st.caption("Were you invited to answer a questionnaire? Open the link or scan the QR code you were given.")
    existing, new = st.tabs(["Sign in", "Create an account"])
    with existing, st.form("login"):
        username = st.text_input("Username")
        password = st.text_input("Password", type="password")
        if st.form_submit_button("Sign in", type="primary"):
            user, message = attempt_login(username.strip(), password)
            if user:
                sign_in(user)
            st.error(message)
    with new:
        if not switched_on("ALLOW_SIGNUP"):
            st.info("New accounts are closed. Ask the administrator of this app for access.")
            return False
        with st.form("signup"):
            username = st.text_input("Choose a username", max_chars=30)
            password = st.text_input("Choose a password", type="password",
                                     help=f"At least {MIN_PASSWORD} characters.")
            repeat = st.text_input("Repeat the password", type="password")
            code = st.text_input("Sign-up code") if setting("SIGNUP_CODE", "") else ""
            st.caption("Other researchers cannot see your questionnaires or answers. "
                       "The administrator of this app can.")
            if st.form_submit_button("Create account", type="primary"):
                user, message = create_researcher(username, password, repeat, code)
                if user:
                    sign_in(user)
                st.error(message)
    return False


# ------------------------------------------------------------
# Respondent page
# ------------------------------------------------------------
def device_id():
    """Random marker kept in a browser cookie. It identifies a browser, not a person."""
    value = st.context.cookies.get(DEVICE_COOKIE, "")
    if not re.fullmatch(r"[0-9a-f]{32}", value):
        value = st.session_state.setdefault("device_id", secrets.token_hex(16))
    st.html(
        f"<script>document.cookie='{DEVICE_COOKIE}={value}; max-age=31536000; path=/; SameSite=Lax';</script>",
        unsafe_allow_javascript=True,
    )
    return value


def plain(text):
    """Show uploaded text exactly as written ($, * and _ have special meanings in Streamlit)."""
    text = re.sub(r"([\\`*_{}\[\]<>#$~|:])", r"\\\1", text)
    return re.sub(r"^(\d*)([.)+-])", r"\1\\\2", text)  # a leading "1." or "-" would become a list


def show_intro(definition):
    for paragraph in definition["intro"].split("\n"):
        if paragraph.strip():
            st.write(plain(paragraph.strip()))


def ask(q, number, key):
    """Draw one question and return the answer (None when it was left empty)."""
    label = f"{number}\\. {plain(q['text'])}" + ("" if q["required"] else " (optional)")
    if q["type"] == SCALE:
        return st.radio(label, q["options"], horizontal=True, index=None, key=key, format_func=plain)
    if q["type"] == CHOICE:
        return st.selectbox(label, q["options"], index=None, placeholder="Select one", key=key)
    if q["type"] == MULTI:
        return st.multiselect(label, q["options"], placeholder="Select all that apply", key=key) or None
    if q["type"] == NUMBER:
        return st.number_input(label, value=None, step=1.0, format="%g", key=key)
    answer = st.text_area(label, max_chars=MAX_TEXT_ANSWER, height=90, key=key) or ""
    # Keep line breaks, but drop control characters that Excel cannot store.
    return "".join(ch for ch in answer if ch.isprintable() or ch == "\n").strip() or None


def sections_in_order(questions):
    """[(section, [(number, question), ...])] following the order of the questionnaire."""
    blocks = []
    for number, q in enumerate(questions, start=1):
        if not blocks or blocks[-1][0] != q["section"]:
            blocks.append((q["section"], []))
        blocks[-1][1].append((number, q))
    return blocks


def exit_options(q):
    return [o for o in q["options"] if q["type"] == CHOICE and EXIT_HINT.search(o)]


def show_section(definition, section):
    st.subheader(plain(section))
    if definition.get("instructions", {}).get(section):
        st.write(plain(definition["instructions"][section]))


def show_survey(survey_id):
    survey = get_survey(survey_id)
    if survey is None or survey["status"] == "draft":
        st.title("Questionnaire not found")
        st.info("Check the link or scan the QR code again.")
        return
    definition = survey["definition"]
    st.title(plain(definition["title"]))
    show_intro(definition)
    if st.session_state.get(f"submitted_{survey_id}"):
        st.success("Thank you for your participation! Your answers have been submitted.")
        return
    if survey["status"] != "open":
        st.info("This questionnaire is closed and no longer accepts answers. Thank you for your interest.")
        return

    codes_required = codes_needed(survey_id)
    device_hash = digest(device_id()) if switched_on("ONE_PER_BROWSER") else None
    if device_hash and exists(survey_id, "device_hash", device_hash):
        st.info("A response has already been submitted from this browser. Thank you for taking part.")
        return

    st.info(
        "This questionnaire is for research. Participation is voluntary. "
        "Do not enter your name, phone number, or other identifying details. "
        "Your answers are stored for analysis."
        + (" A random browser cookie is used only to prevent repeat submissions." if device_hash else "")
    )

    # If the researcher edits the questions, the keys change and no old answer can slip into a new question.
    version = digest(json.dumps(definition, sort_keys=True))[:8]
    questions = definition["questions"]
    answers = {}
    # Screening questions come first, outside the form, so nobody fills in a survey that is not for them.
    for number, q in enumerate(questions, start=1):
        if not exit_options(q):
            continue
        answer = st.radio(f"{number}\\. {plain(q['text'])}", q["options"], index=None, format_func=plain,
                          key=f"answer_{survey_id}_{version}_{number}")
        if answer is None:
            st.caption("Please answer this question to continue.")
            return
        if answer in exit_options(q):
            st.info("Thank you for your interest. The rest of this survey does not apply to you, "
                    "so there is nothing more to answer. You can close this page.")
            return
        answers[q["code"]] = answer

    # clear_on_submit=False: a validation error must not erase the respondent's answers.
    with st.form("survey", clear_on_submit=False):
        st.subheader("Consent")
        consent = st.radio(
            "I have read the information above and agree to participate voluntarily.",
            ["Yes, I agree", "No, I do not agree"],
            index=None,
        )
        access_code = ""
        if codes_required:
            access_code = st.text_input("Participation code").strip().upper()

        for section, items in sections_in_order(questions):
            items = [(number, q) for number, q in items if q["code"] not in answers]
            if not items:
                continue
            st.divider()
            show_section(definition, section)
            for number, q in items:
                answers[q["code"]] = ask(q, number, f"answer_{survey_id}_{version}_{number}")
        submitted = st.form_submit_button("Submit questionnaire", type="primary", width="stretch")

    if not submitted:
        return
    missing = [str(n) for n, q in enumerate(questions, start=1) if q["required"] and answers[q["code"]] is None]
    if consent != "Yes, I agree":
        st.error("You must agree to participate before submitting the questionnaire.")
    elif codes_required and not code_is_valid(survey_id, access_code):
        st.error("That participation code is not valid.")
    elif missing:
        st.error("Please answer these questions: " + ", ".join(missing))
    else:
        submission_id = st.session_state.setdefault(f"submission_{survey_id}", secrets.token_hex(16))
        try:
            save_response(survey_id, answers, submission_id, device_hash,
                          digest(access_code) if codes_required else None)
        except DuplicateSubmission:
            st.error("A response has already been submitted with this browser or participation code.")
        except Exception:
            log.exception("Could not save a response")
            st.error("Your response could not be saved. Your answers are still here; please try again.")
        else:
            st.session_state[f"submitted_{survey_id}"] = True
            st.rerun()


# ------------------------------------------------------------
# Dashboard: upload and edit a questionnaire
# ------------------------------------------------------------
MANAGE, UPLOAD, ACCOUNT = "My questionnaires", "Upload a questionnaire", "Account"


def go_to(view, survey_id=None, message=None):
    """Switch page on the next run (a widget's value cannot be changed after it is drawn)."""
    st.session_state["go_to"] = (view, survey_id, message)
    st.rerun()


def set_draft(definition, notes=(), skipped=(), survey_id=None, source=None):
    st.session_state["draft"] = {
        "definition": definition, "table": questions_to_table(definition["questions"]),
        "notes": list(notes), "skipped": list(skipped),
        "survey_id": survey_id, "source": source, "token": secrets.token_hex(4),
    }


def discard_draft():
    st.session_state.pop("draft", None)
    st.session_state["uploader"] = st.session_state.get("uploader", 0) + 1  # empties the upload box


def park_draft():
    """Keep unfinished edits when the researcher looks at another page and comes back."""
    draft = st.session_state.get("draft")
    if draft and "latest" in draft:
        definition, table = draft["latest"]
        discard_draft()
        st.session_state["draft"] = {**draft, "definition": definition, "table": table.reset_index(drop=True),
                                     "source": None, "token": secrets.token_hex(4)}
        del st.session_state["draft"]["latest"]


def show_upload():
    draft = st.session_state.get("draft")
    if not draft or draft["source"]:
        st.write("Upload your questionnaire as a Word, Excel, CSV, PDF or text file. "
                 "You check the questions before anyone can see them.")
        st.download_button("Download Excel template", template_xlsx(), "questionnaire_template.xlsx",
                           "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
        file = st.file_uploader("Questionnaire file", type=UPLOAD_TYPES,
                                key=f"uploader_{st.session_state.get('uploader', 0)}")
        with st.expander("How should a Word, PDF or text file look?"):
            st.markdown(
                "- Number the questions 1, 2, 3 and put each answer option on its own line (A, B, C or □).\n"
                "- Start each part with a heading such as *Section B: Customer Satisfaction*.\n"
                "- Rating grids work when the answers are column headings and each statement is a row.\n"
                "- Scanned pages and photos cannot be read.")
        if file is None:
            if draft:
                discard_draft()
            return
        data = file.getvalue()
        source = hashlib.sha256(file.name.encode() + data).hexdigest()
        if not draft or draft["source"] != source:
            try:
                definition, notes, skipped = read_questionnaire(file.name, data)
            except QuestionnaireError as error:
                st.session_state.pop("draft", None)
                st.error(str(error))
                return
            set_draft(definition, notes, skipped, source=source)
    edit_draft()


def edit_draft():
    draft = st.session_state["draft"]
    token, definition = draft["token"], draft["definition"]
    st.subheader("Check your questionnaire")
    if draft["source"]:
        st.success(f"{len(draft['table'])} questions found. Compare them with your file and correct anything that is wrong.")
    if draft["notes"]:
        with st.expander(f"Please check: {len(draft['notes'])}", expanded=True):
            st.markdown("\n".join(f"- {plain(note)}" for note in draft["notes"]))
    if draft["skipped"]:
        with st.expander(f"Text that was not used: {len(draft['skipped'])}", expanded=True):
            st.markdown("\n".join(f"- {plain(line)}" for line in draft["skipped"]))

    title = clean(st.text_input("Title", definition["title"], max_chars=200, key=f"title_{token}"))
    intro = st.text_area("Introduction shown to respondents", definition["intro"], max_chars=5000, key=f"intro_{token}",
                         help="Say who you are, what the research is about and how to contact you.")
    st.caption("The app adds its own consent question and privacy notice, so delete those rows if your file has them. "
               "Tick a row on the left to delete it, or use the last line to add one.")
    table = st.data_editor(
        draft["table"], num_rows="dynamic", hide_index=True, width="stretch", key=f"table_{token}",
        column_config={
            "Section": st.column_config.TextColumn(help="Scale questions in one section form one research variable."),
            "Code": st.column_config.TextColumn(help="Data column name. Leave blank to have one made."),
            "Question": st.column_config.TextColumn(width="large"),
            "Type": st.column_config.SelectboxColumn(options=TYPES, default=CHOICE),
            "Options": st.column_config.TextColumn(
                width="large", help="Separate answers with |. The first answer of a scale is scored 1."),
            "Required": st.column_config.CheckboxColumn(default=True),
            "Reverse": st.column_config.CheckboxColumn(default=False, help="Flip the score of an opposite-worded item."),
        },
    )
    draft["latest"] = ({**definition, "title": title, "intro": intro}, table)
    questions, problems = table_to_questions(table)
    if not title:
        problems.append("Write a title.")
    if problems:
        st.error("Fix these before saving:\n" + "\n".join(f"- {plain(p)}" for p in problems))
    else:
        lengths = {}
        for q in questions:
            if q["type"] == SCALE:
                lengths.setdefault(q["section"], set()).add(len(q["options"]))
        for section, sizes in lengths.items():
            if len(sizes) > 1:
                st.warning(plain(f"{section} mixes scales of different lengths, so its average score is hard to interpret."))
        for q in questions:
            for option in exit_options(q):
                st.info(plain(f'Anyone who answers "{option}" is thanked and leaves the survey. Nothing is saved for them.'))
        with st.expander("Preview as respondents will see it"):
            for section, items in sections_in_order(questions):
                show_section(definition, section)
                for number, q in items:
                    ask({**q, "required": True}, number, f"preview_{token}_{number}_{q['type']}")

    save, publish, cancel = st.columns(3)
    save = save.button("Save as draft", disabled=bool(problems), width="stretch")
    publish = publish.button("Publish", type="primary", disabled=bool(problems), width="stretch")
    if cancel.button("Cancel", width="stretch"):
        survey_id = draft["survey_id"]
        discard_draft()
        go_to(MANAGE, survey_id)
    if not (save or publish):
        return
    new = {"title": title, "intro": intro.strip(), "instructions": definition.get("instructions", {}),
           "questions": questions}
    status, survey_id = "open" if publish else "draft", draft["survey_id"]
    if survey_id is None:
        survey_id = create_survey(st.session_state["user"], new, status)
    elif not replace_definition(survey_id, new, status):
        st.error("Someone has already answered this questionnaire, so its questions can no longer change. "
                 "Cancel, then make a copy from the Settings tab.")
        return
    discard_draft()
    go_to(MANAGE, survey_id, "Published. Share the link or QR code from the Share tab." if publish
          else "Saved as a draft. Nobody can answer it until you publish it.")


# ------------------------------------------------------------
# Dashboard: results
# ------------------------------------------------------------
@st.fragment(run_every="30s")
def live_counts(survey):
    data, definition = load_responses(survey), survey["definition"]
    zone, place = local_zone()
    today = datetime.now(zone).strftime("%Y-%m-%d")
    total, target = len(data), survey["target"]
    m1, m2, m3 = st.columns(3)
    m1.metric("Total responses", total)
    m2.metric(f"Today ({place} time)", int(data["submitted_at_local"].str.startswith(today).sum()) if total else 0)
    m3.metric(f"Latest ({place} time)", data["submitted_at_local"].iloc[0][5:16] if total else "–")
    if target > 0:
        st.progress(min(total / target, 1.0), text=f"{total} of {target} target responses")
    if total:
        choices = {q["code"]: q for q in definition["questions"] if q["type"] in (CHOICE, MULTI)}
        if choices:
            code = st.selectbox("Show answers to", list(choices), format_func=lambda c: choices[c]["text"],
                                key=f"chart_{survey['id']}")
            table = frequency_table(data, {"questions": [choices[code]]})
            st.bar_chart(table, x="Answer", y="Count", sort=False)
        names = list(mean_columns(definition).values())
        if names:
            st.write("Average score by research variable")
            st.dataframe(data[names].mean().rename("Average score").round(2).to_frame())
    st.caption("Updates every 30 seconds.")


def spreadsheet_safe(data):
    """Stop a typed answer such as =1+1 from running as a formula in Excel."""
    def fix(value):
        return "'" + value if isinstance(value, str) and value.lstrip()[:1] in ("=", "+", "-", "@") else value

    return data.apply(lambda column: column if pd.api.types.is_numeric_dtype(column) else column.map(fix))


def codebook(definition):
    rows = []
    for q in definition["questions"]:
        coding = "; ".join(q["options"])
        if q["type"] == SCALE:
            size = len(q["options"])
            coding = "; ".join(f"{size + 1 - n if q['reverse'] else n}={o}" for n, o in enumerate(q["options"], start=1))
        rows.append({"Variable": q["code"], "Section": q["section"], "Question": q["text"], "Type": q["type"],
                     "Coding": coding, "Reverse-scored": "Yes" if q["reverse"] else ""})
    for section, name in mean_columns(definition).items():
        rows.append({"Variable": name, "Section": section, "Question": "", "Type": "Composite mean",
                     "Coding": "Average of the scale items in this section", "Reverse-scored": ""})
    return pd.DataFrame(rows)


def excel_export(data, definition):
    output = BytesIO()
    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        spreadsheet_safe(data).to_excel(writer, sheet_name="Responses", index=False)
        spreadsheet_safe(codebook(definition)).to_excel(writer, sheet_name="Codebook", index=False)
        frequencies = frequency_table(data, definition)
        if len(frequencies):
            spreadsheet_safe(frequencies).to_excel(writer, sheet_name="Frequencies", index=False)
        if scale_groups(definition):
            scales, items = reliability_tables(data, definition)
            spreadsheet_safe(scales).to_excel(writer, sheet_name="Reliability", index=False)
            spreadsheet_safe(items).to_excel(writer, sheet_name="Item statistics", index=False)
            names = list(mean_columns(definition).values())
            if len(names) > 1:
                correlation_table(data, names).to_excel(writer, sheet_name="Correlation", index=False)
    return output.getvalue()


def show_statistics(data, survey):
    definition, key = survey["definition"], survey["id"]
    if len(data) < 3:
        st.info("Statistical analysis appears once there are at least 3 responses.")
        return
    if len(data) < 30:
        st.warning(f"Only {len(data)} responses. Treat these results as a pilot check, not findings.")

    frequencies = frequency_table(data, definition)
    if len(frequencies):
        st.subheader("Frequencies")
        st.dataframe(frequencies.round(1), hide_index=True, width="stretch")

    names = mean_columns(definition)
    columns = list(names.values())
    numbers = [q["code"] for q in definition["questions"] if q["type"] == NUMBER]
    if columns:
        st.subheader("Reliability (Cronbach's alpha)")
        scales, items = reliability_tables(data, definition)
        st.dataframe(scales.round(3), hide_index=True, width="stretch")
        st.caption("0.70 or higher is the usual rule of thumb. A negative value often means an item is worded in the "
                   "opposite direction and was not marked Reverse. A section with one item has no alpha.")
        with st.expander("Item statistics"):
            st.dataframe(items.round(3), hide_index=True, width="stretch")
    if columns or numbers:
        st.subheader("Descriptive statistics")
        st.dataframe(data[columns + numbers].describe().T.round(3), width="stretch")
    variables = columns + numbers
    if len(variables) < 2:
        st.info("Correlation and regression need at least two scale sections or number questions.")
        return

    st.subheader("Correlation")
    method = st.radio("Method", ["pearson", "spearman"], horizontal=True, format_func=str.title, key=f"method_{key}")
    st.dataframe(correlation_table(data, variables, method).round(4), hide_index=True, width="stretch")

    st.subheader("Multiple linear regression")
    # Questionnaires usually end with the outcome, here Impulse Buying Behavior.
    outcome = st.selectbox("Dependent variable", variables, index=max(len(columns) - 1, 0), key=f"outcome_{key}")
    options = [column for column in variables if column != outcome]
    predictors = st.multiselect("Independent variables", options, default=[c for c in columns if c != outcome],
                                key=f"predictors_{key}_{outcome}")
    if not predictors:
        st.info("Choose at least one independent variable.")
        return
    try:
        coefficients, fit = linear_regression(data, outcome, predictors)
    except ValueError as error:
        st.info(str(error))
        return
    st.dataframe(coefficients.round(4), hide_index=True, width="stretch")
    st.dataframe(pd.DataFrame([fit]).round(4), hide_index=True, width="stretch")
    st.caption("A p value shown as 0 means p < 0.0001. Check residual assumptions before reporting; "
               "a cross-sectional survey shows association, not cause.")


def app_address():
    """PUBLIC_URL, or else the address this page was opened with."""
    # Streamlit Community Cloud adds "/~/+/" to the address it reports.
    return str(setting("PUBLIC_URL", "")) or re.sub(r"/~/\+.*$", "", getattr(st.context, "url", None) or "")


def show_share(survey):
    survey_id = survey["id"]
    if survey["status"] != "open":
        st.warning("This questionnaire is not open, so respondents cannot answer it yet. Publish it on the Settings tab.")
    st.subheader("Link and QR code")
    base = st.text_input("Public app address", value=app_address(),
                         placeholder="https://your-survey.example.com", key="public_url").strip()
    base = re.split(r"[?#]", base)[0].rstrip("/")
    if not base:
        st.info("Enter the deployed app address (or set PUBLIC_URL in secrets).")
    elif not re.match(r"https?://[^\s]+$", base) or len(base) > 500:
        st.error("Enter a full address starting with https://")
    else:
        if "localhost" in base or "127.0.0.1" in base:
            st.warning("This address only works on your own computer.")
        url = base if survey_id == MAIN_SURVEY_ID else f"{base}/?s={survey_id}"
        st.code(url, language=None)
        image = qr_png(url)
        st.image(image, width=300)
        st.download_button("Download QR code (PNG)", image, f"survey_qr_{survey_id}.png", "image/png")

    st.subheader("Participation codes (optional, strictest duplicate protection)")
    st.write("Give each respondent one code. Once codes exist, nobody can answer without one, and each works once.")
    count = st.number_input("How many codes?", 1, 2000, 100, key=f"count_{survey_id}")
    if st.button("Generate codes", key=f"generate_{survey_id}"):
        st.session_state[f"codes_{survey_id}"] = add_codes(survey_id, int(count))
    codes = st.session_state.get(f"codes_{survey_id}")
    if codes:
        st.success(f"{len(codes)} codes are active. Download them now: they cannot be shown again after you sign out.")
        st.download_button("Download codes", "\n".join(codes), f"participation_codes_{survey_id}.txt")
    if codes_needed(survey_id):
        st.write("Codes are currently required.")
        if st.button("Stop requiring codes", key=f"remove_{survey_id}"):
            remove_codes(survey_id)
            st.session_state.pop(f"codes_{survey_id}", None)
            st.rerun()


def show_settings(survey):
    survey_id, status = survey["id"], survey["status"]
    answered = count_responses(survey_id)
    st.subheader("Collecting answers")
    if status == "open":
        st.write("The questionnaire is open.")
        if st.button("Close questionnaire", key=f"close_{survey_id}"):
            update_survey(survey_id, "status", "closed")
            go_to(MANAGE, survey_id, "Closed. No more answers are accepted.")
    else:
        st.write("This is a draft." if status == "draft" else "The questionnaire is closed.")
        if st.button("Publish" if status == "draft" else "Reopen", type="primary", key=f"open_{survey_id}"):
            update_survey(survey_id, "status", "open")
            go_to(MANAGE, survey_id, "The questionnaire is open.")
    target = st.number_input("Target number of responses (0 = none)", 0, 1_000_000, survey["target"],
                             key=f"target_{survey_id}")
    if int(target) != survey["target"]:
        update_survey(survey_id, "target", int(target))
        st.rerun()

    st.subheader("Questions")
    if answered:
        st.write("The questions are locked because people have answered. Make a copy to change them.")
    elif st.button("Edit questions", key=f"edit_{survey_id}"):
        set_draft(survey["definition"], survey_id=survey_id)
        go_to(UPLOAD)
    if st.button("Make a copy", key=f"copy_{survey_id}"):
        set_draft({**survey["definition"], "title": f"{survey['title']} (copy)"})
        go_to(UPLOAD)

    if not answered and survey_id != MAIN_SURVEY_ID:
        st.subheader("Delete")
        sure = st.checkbox("I want to delete this questionnaire", key=f"sure_{survey_id}")
        if st.button("Delete questionnaire", disabled=not sure, key=f"delete_{survey_id}"):
            if delete_unused_survey(survey_id):
                go_to(MANAGE, None, "Questionnaire deleted.")
            st.error("Someone has just answered, so it was not deleted.")


def show_questionnaires():
    park_draft()
    user = st.session_state["user"]
    surveys = {s["id"]: s for s in visible_surveys(user)}
    if not surveys:
        st.info("You have no questionnaires yet. Upload your first one to get its link and QR code.")
        if st.button("Upload a questionnaire", type="primary"):
            go_to(UPLOAD)
        return
    if st.session_state.get("selected_survey") not in surveys:
        st.session_state.pop("selected_survey", None)

    def describe(survey_id):
        survey = surveys[survey_id]
        owner = ", main survey" if survey_id == MAIN_SURVEY_ID else \
            f", by {survey['owner']}" if survey["owner"] != user else ""
        return f"{survey['title']} ({survey['status']}{owner})"

    survey_id = st.selectbox("Questionnaire", list(surveys), key="selected_survey", format_func=describe)
    survey = surveys[survey_id]
    overview, responses, statistics, share, settings = st.tabs(["Overview", "Data", "Statistics", "Share", "Settings"])
    with overview:
        live_counts(survey)
    data = load_responses(survey)
    with responses:
        if data.empty:
            st.info("No questionnaire responses have been submitted yet.")
        else:
            st.dataframe(data, hide_index=True, width="stretch")
            st.download_button("Download cleaned data (CSV)",
                               spreadsheet_safe(data).to_csv(index=False).encode("utf-8-sig"),
                               f"survey_{survey_id}_cleaned.csv", "text/csv", width="stretch")
            st.download_button(
                "Download Excel workbook (data, codebook, statistics)", excel_export(data, survey["definition"]),
                f"survey_{survey_id}_data.xlsx",
                "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", width="stretch")
    with statistics:
        show_statistics(data, survey)
    with share:
        show_share(survey)
    with settings:
        show_settings(survey)


def show_account():
    park_draft()
    user = st.session_state["user"]
    st.subheader("Change your password")
    if is_admin(user):
        st.write("The administrator password is set in the app secrets.")
        st.subheader("Reset a researcher's password")
        with connect_db() as conn:
            names = [row[0] for row in conn.execute("SELECT username FROM researchers ORDER BY username").fetchall()]
        name = st.selectbox("Researcher", names, index=None, placeholder="Select one")
        if st.button("Reset password", disabled=name is None):
            temporary = secrets.token_urlsafe(9)
            set_password(name, temporary)
            st.success(f"Temporary password for {plain(name)}. It is shown only once:")
            st.code(temporary, language=None)
        return
    with st.form("password", clear_on_submit=True):
        current = st.text_input("Current password", type="password")
        password = st.text_input("New password", type="password", help=f"At least {MIN_PASSWORD} characters.")
        repeat = st.text_input("Repeat the new password", type="password")
        if st.form_submit_button("Change password", type="primary"):
            if len(password) < MIN_PASSWORD or password != repeat:
                st.error(f"The new passwords must match and have at least {MIN_PASSWORD} characters.")
            elif attempt_login(user, current)[0] is None:
                st.error("The current password is not correct.")
            else:
                set_password(user, password)
                st.success("Password changed.")
    st.caption("There is no email reset. If you forget your password, ask the administrator of this app.")


def show_dashboard():
    st.title("Researcher Dashboard")
    if not require_login():
        return
    left, right = st.columns([4, 1])
    left.caption(f"Signed in as {plain(st.session_state['user'])}")
    if right.button("Sign out"):
        st.session_state.clear()  # also forgets the draft and any participation codes
        st.rerun()

    if not using_postgres():
        st.error("Storage: local SQLite file. Accounts and answers can be LOST when the host restarts. "
                 "Set DATABASE_URL before collecting real data.")

    view, survey_id, message = st.session_state.pop("go_to", (None, None, None))
    if view:
        st.session_state["view"] = view
        if survey_id:
            st.session_state["selected_survey"] = survey_id
    if message:
        st.success(message)
    page = st.radio("Page", [MANAGE, UPLOAD, ACCOUNT], horizontal=True, key="view", label_visibility="collapsed")
    if page == UPLOAD:
        show_upload()
    elif page == ACCOUNT:
        show_account()
    else:
        show_questionnaires()


def main():
    dashboard = st.query_params.get("page") == "admin"
    st.set_page_config(page_title="Researcher Dashboard" if dashboard else "Survey", page_icon="📊",
                       layout="wide" if dashboard and "user" in st.session_state else "centered")
    try:
        init_db()
    except Exception:
        log.exception("Database is not available")
        st.error("The survey is temporarily unavailable. Please try again in a few minutes.")
        st.stop()
    if dashboard:
        show_dashboard()
    else:
        show_survey(st.query_params.get("s") or MAIN_SURVEY_ID)


if __name__ == "__main__":
    if sys.argv[1:] == ["hash-password"]:
        first = getpass("New password: ")
        if len(first) < 10 or first != getpass("Repeat password: "):
            sys.exit("Passwords must match and be at least 10 characters.")
        print(f'ADMIN_PASSWORD_HASH = "{hash_password(first)}"')
    else:
        main()
