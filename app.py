from __future__ import annotations

import json
import re
import sqlite3
from contextlib import closing
from io import BytesIO
from pathlib import Path
from typing import Any
from xml.sax.saxutils import escape

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import LongTable, Paragraph, SimpleDocTemplate, Spacer, TableStyle
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupShuffleSplit


DATABASE_PATH = Path(__file__).with_name("student_performance.db")
PASS_MARK = 50
ATTENDANCE_WARNING = 75
FEATURE_COLUMNS = [
    "attendance_pct",
    "study_hours_per_week",
    "internal_marks",
    "assignment_score",
    "previous_score",
]
REQUIRED_COLUMNS = ["student_id", *FEATURE_COLUMNS, "final_score"]
IMPORT_COLUMN_ALIASES = {
    "student_id": {
        "id",
        "studentid",
        "studentnumber",
        "studentno",
        "rollnumber",
        "rollno",
        "roll",
        "registrationnumber",
        "registrationno",
        "admissionnumber",
        "admissionno",
    },
    "student_name": {"name", "fullname", "studentfullname"},
    "class_name": {"class", "section", "grade", "cohort"},
    "semester": {"term", "termname", "semestername", "academicterm"},
    "attendance_pct": {
        "attendance",
        "attendancepercent",
        "attendancepercentage",
        "attendancerate",
        "attendpct",
        "attendancepercentages",
    },
    "study_hours_per_week": {
        "studyhours",
        "studyhoursperweek",
        "weeklystudyhours",
        "hoursstudied",
        "hoursstudiedperweek",
        "studytime",
        "weeklyhours",
    },
    "internal_marks": {
        "internal",
        "internalmarks",
        "internalassessment",
        "internalassessmentmarks",
        "midterm",
        "midtermmarks",
        "midtermscore",
        "g1",
    },
    "assignment_score": {
        "assignment",
        "assignments",
        "assignmentmarks",
        "assignmentscore",
        "homework",
        "homeworkmarks",
        "coursework",
        "courseworkmarks",
    },
    "previous_score": {
        "previousmarks",
        "previousscore",
        "previoussemester",
        "previoussemesterscore",
        "previousgrade",
        "lastscore",
        "lastsemester",
        "g2",
    },
    "final_score": {
        "finalmarks",
        "finalscore",
        "finalgrade",
        "finalexammarks",
        "exammarks",
        "examscore",
        "examinationmarks",
        "resultscore",
        "grade",
        "g3",
    },
}
RECORD_COLUMNS = [
    "student_id",
    "student_name",
    "class_name",
    "semester",
    *FEATURE_COLUMNS,
    "final_score",
    "subject_marks",
]
SCORE_COLUMNS = [
    "internal_marks",
    "assignment_score",
    "previous_score",
    "final_score",
]


def normalized_header(value: Any) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(value).strip().lower().lstrip("\ufeff")).strip("_")


def normalize_import_columns(data: pd.DataFrame) -> pd.DataFrame:
    aliases = {
        normalized_header(alias).replace("_", ""): canonical
        for canonical, names in IMPORT_COLUMN_ALIASES.items()
        for alias in {canonical, *names}
    }
    data = data.copy()
    normalized_columns: dict[Any, str] = {}
    seen_canonical: dict[str, str] = {}
    for column in data.columns:
        normalized = normalized_header(column)
        canonical = aliases.get(normalized.replace("_", ""), normalized)
        if canonical in seen_canonical:
            raise ValueError(
                f"Both '{seen_canonical[canonical]}' and '{column}' map to "
                f"'{canonical}'. Keep only one of these columns."
            )
        normalized_columns[column] = canonical
        seen_canonical[canonical] = str(column)
    return data.rename(columns=normalized_columns)


def read_uploaded_file(upload: Any) -> pd.DataFrame:
    content = upload.getvalue()
    filename = upload.name.lower()
    if filename.endswith((".xlsx", ".xls")):
        return pd.read_excel(BytesIO(content))
    try:
        return pd.read_csv(BytesIO(content), sep=None, engine="python", encoding="utf-8-sig")
    except UnicodeDecodeError:
        return pd.read_csv(BytesIO(content), sep=None, engine="python", encoding="cp1252")


def connect_database() -> sqlite3.Connection:
    connection = sqlite3.connect(DATABASE_PATH, timeout=10)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    return connection


def initialize_database() -> None:
    with closing(connect_database()) as connection, connection:
        connection.executescript(
            """
            CREATE TABLE IF NOT EXISTS students (
                student_id TEXT PRIMARY KEY,
                student_name TEXT NOT NULL,
                class_name TEXT NOT NULL,
                registered_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            );
            CREATE TABLE IF NOT EXISTS academic_records (
                record_id INTEGER PRIMARY KEY AUTOINCREMENT,
                student_id TEXT NOT NULL REFERENCES students(student_id) ON DELETE CASCADE,
                semester TEXT NOT NULL,
                attendance_pct REAL NOT NULL,
                study_hours_per_week REAL NOT NULL,
                internal_marks REAL NOT NULL,
                assignment_score REAL NOT NULL,
                previous_score REAL NOT NULL,
                final_score REAL NOT NULL,
                subject_marks TEXT NOT NULL DEFAULT '{}',
                UNIQUE (student_id, semester)
            );
            """
        )


def save_records(records: list[dict[str, Any]]) -> None:
    with closing(connect_database()) as connection, connection:
        for record in records:
            connection.execute(
                """
                INSERT INTO students (student_id, student_name, class_name)
                VALUES (?, ?, ?)
                ON CONFLICT(student_id) DO UPDATE SET
                    student_name = excluded.student_name,
                    class_name = excluded.class_name
                """,
                (record["student_id"], record["student_name"], record["class_name"]),
            )
            connection.execute(
                """
                INSERT INTO academic_records (
                    student_id, semester, attendance_pct, study_hours_per_week,
                    internal_marks, assignment_score, previous_score, final_score, subject_marks
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(student_id, semester) DO UPDATE SET
                    attendance_pct = excluded.attendance_pct,
                    study_hours_per_week = excluded.study_hours_per_week,
                    internal_marks = excluded.internal_marks,
                    assignment_score = excluded.assignment_score,
                    previous_score = excluded.previous_score,
                    final_score = excluded.final_score,
                    subject_marks = excluded.subject_marks
                """,
                (
                    record["student_id"],
                    record["semester"],
                    record["attendance_pct"],
                    record["study_hours_per_week"],
                    record["internal_marks"],
                    record["assignment_score"],
                    record["previous_score"],
                    record["final_score"],
                    json.dumps(record["subject_marks"], sort_keys=True),
                ),
            )


def load_saved_records() -> pd.DataFrame:
    with closing(connect_database()) as connection:
        rows = connection.execute(
            """
            SELECT s.student_id, s.student_name, s.class_name, a.semester,
                   a.attendance_pct, a.study_hours_per_week, a.internal_marks,
                   a.assignment_score, a.previous_score, a.final_score, a.subject_marks
            FROM students AS s
            JOIN academic_records AS a USING (student_id)
            ORDER BY s.student_id, a.semester
            """
        ).fetchall()
    records = [dict(row) for row in rows]
    for record in records:
        record["subject_marks"] = json.loads(record["subject_marks"])
    return pd.DataFrame(records, columns=RECORD_COLUMNS)


def delete_student(student_id: str) -> None:
    with closing(connect_database()) as connection, connection:
        connection.execute("DELETE FROM students WHERE student_id = ?", (student_id,))


def parse_subject_marks(value: Any) -> dict[str, float]:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return {}
    if isinstance(value, dict):
        raw_marks = value
    elif isinstance(value, str) and value.strip():
        try:
            raw_marks = json.loads(value)
        except json.JSONDecodeError as error:
            raise ValueError("subject_marks must be valid JSON, such as {\"Math\": 82}.") from error
        if not isinstance(raw_marks, dict):
            raise ValueError("subject_marks must be a JSON object mapping subjects to marks.")
    else:
        return {}

    marks: dict[str, float] = {}
    for subject, score in raw_marks.items():
        subject_name = str(subject).strip()
        try:
            numeric_score = float(score)
        except (TypeError, ValueError) as error:
            raise ValueError(f"Marks for {subject_name or 'a subject'} must be numeric.") from error
        if not subject_name:
            raise ValueError("Subject names cannot be blank.")
        if not np.isfinite(numeric_score) or not 0 <= numeric_score <= 100:
            raise ValueError(f"Marks for {subject_name} must be between 0 and 100.")
        marks[subject_name] = round(numeric_score, 2)
    return marks


def combine_student_semester_rows(
    records: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for record in records:
        key = (record["student_id"], record["semester"])
        grouped.setdefault(key, []).append(record)

    combined_records: list[dict[str, Any]] = []
    for (student_id, semester), rows in grouped.items():
        names = {
            row["student_name"]
            for row in rows
            if row["student_name"] and row["student_name"] != student_id
        }
        classes = {
            row["class_name"]
            for row in rows
            if row["class_name"] and row["class_name"] != "Unassigned"
        }
        if len(names) != 1:
            if len(names) > 1:
                raise ValueError(
                    f"Student {student_id} has conflicting names in {semester}. "
                    "Correct the file so each student has one consistent name."
                )
        if len(classes) != 1:
            if len(classes) > 1:
                raise ValueError(
                    f"Student {student_id} has conflicting classes in {semester}. "
                    "Correct the file so each student has one consistent class."
                )

        combined = rows[0].copy()
        combined["student_name"] = next(iter(names), student_id)
        combined["class_name"] = next(iter(classes), "Unassigned")
        for column in [*FEATURE_COLUMNS, "final_score"]:
            valid_values = [
                row[column]
                for row in rows
                if row[column] is not None and np.isfinite(row[column])
            ]
            if not valid_values:
                raise ValueError(
                    f"No valid {column} value for student {student_id} in {semester}."
                )
            combined[column] = float(np.mean(valid_values))

        subject_scores: dict[str, list[float]] = {}
        for row in rows:
            for subject, marks in row["subject_marks"].items():
                subject_scores.setdefault(subject, []).append(marks)
        combined["subject_marks"] = {
            subject: round(float(np.mean(scores)), 2)
            for subject, scores in subject_scores.items()
        }
        combined_records.append(combined)
    return combined_records


def validate_data(data: pd.DataFrame) -> tuple[pd.DataFrame | None, str | None]:
    try:
        data = normalize_import_columns(data)
    except ValueError as error:
        return None, str(error)
    missing_columns = [column for column in REQUIRED_COLUMNS if column not in data.columns]
    if missing_columns:
        return (
            None,
            f"Missing required columns: {', '.join(missing_columns)}. "
            f"Detected columns: {', '.join(str(column) for column in data.columns)}.",
        )
    if data.empty:
        return None, "The uploaded file has no student records."

    normalized: list[dict[str, Any]] = []
    for row_number, (_, row) in enumerate(data.iterrows(), start=2):
        student_id = str(row["student_id"]).strip() if pd.notna(row["student_id"]) else ""
        if not student_id or student_id.lower() == "nan":
            return None, f"Row {row_number}: student_id is missing."
        if re.fullmatch(r"\d+\.0+", student_id):
            student_id = student_id.split(".", maxsplit=1)[0]
        record: dict[str, Any] = {
            "student_id": student_id,
            "student_name": str(row.get("student_name", student_id)).strip(),
            "class_name": str(row.get("class_name", "Unassigned")).strip(),
            "semester": str(row.get("semester", "Semester 1")).strip(),
        }
        if record["student_name"].lower() in {"", "nan", "none"}:
            record["student_name"] = student_id
        if record["class_name"].lower() in {"", "nan", "none"}:
            record["class_name"] = "Unassigned"
        if record["semester"].lower() in {"", "nan", "none"}:
            record["semester"] = "Semester 1"

        for column in [*FEATURE_COLUMNS, "final_score"]:
            raw_value = row[column]
            if pd.isna(raw_value) or (isinstance(raw_value, str) and not raw_value.strip()):
                record[column] = None
                continue
            numeric_value = (
                raw_value.strip().replace(",", "").replace("%", "")
                if isinstance(raw_value, str)
                else raw_value
            )
            value = pd.to_numeric(numeric_value, errors="coerce")
            if pd.isna(value) or not np.isfinite(float(value)):
                return None, f"Row {row_number}: {column} contains a non-numeric value."
            record[column] = float(value)
        for column in ["attendance_pct", *SCORE_COLUMNS]:
            if record[column] is not None and not 0 <= record[column] <= 100:
                return None, f"Row {row_number}: {column} must be between 0 and 100."
        if (
            record["study_hours_per_week"] is not None
            and not 0 <= record["study_hours_per_week"] <= 168
        ):
            return None, f"Row {row_number}: study_hours_per_week must be between 0 and 168."

        try:
            subjects = parse_subject_marks(row.get("subject_marks"))
            for column in data.columns:
                if column.startswith(("subject_", "marks_")) and pd.notna(row[column]):
                    subject_name = re.sub(r"^(subject_|marks_)", "", column).replace("_", " ").title()
                    subjects.update(parse_subject_marks({subject_name: row[column]}))
            subject_column = next(
                (column for column in ["subject", "subject_name", "course"] if column in data.columns),
                None,
            )
            marks_column = next(
                (
                    column
                    for column in ["marks_obtained", "subject_score", "marks", "score"]
                    if column in data.columns
                ),
                None,
            )
            if (
                subject_column is not None
                and marks_column is not None
                and pd.notna(row[subject_column])
                and pd.notna(row[marks_column])
            ):
                subject_name = str(row[subject_column]).strip()
                subjects.update(
                    parse_subject_marks({subject_name: row[marks_column]})
                )
        except ValueError as error:
            return None, f"Row {row_number}: {error}"
        record["subject_marks"] = subjects
        normalized.append(record)

    try:
        combined_records = combine_student_semester_rows(normalized)
    except ValueError as error:
        return None, str(error)
    return pd.DataFrame(combined_records, columns=RECORD_COLUMNS), None


def performance_category(score: float) -> str:
    if score < 40:
        return "At risk"
    if score < PASS_MARK:
        return "Needs support"
    if score < 75:
        return "Satisfactory"
    return "Excellent"


def add_analytics(data: pd.DataFrame) -> pd.DataFrame:
    result = data.copy()
    result["performance"] = result["final_score"].map(performance_category)
    result["risk_flags"] = result.apply(get_risk_flags, axis=1)
    result["support_areas"] = result.apply(get_support_areas, axis=1)
    return result


def get_risk_flags(record: pd.Series) -> str:
    flags = []
    if record["final_score"] < PASS_MARK:
        flags.append("Low marks")
    if record["attendance_pct"] < ATTENDANCE_WARNING:
        flags.append("Poor attendance")
    if record["final_score"] < record["previous_score"] - 5:
        flags.append("Declining performance")
    return ", ".join(flags) if flags else "No current flags"


def get_support_areas(record: pd.Series) -> str:
    areas = []
    if record["attendance_pct"] < ATTENDANCE_WARNING:
        areas.append("Attendance follow-up")
    if record["internal_marks"] < 60:
        areas.append("Internal assessment")
    if record["assignment_score"] < 60:
        areas.append("Assignment support")
    if record["study_hours_per_week"] < 5:
        areas.append("Study routine")
    if record["final_score"] < record["previous_score"] - 5:
        areas.append("Review recent decline")
    if record["final_score"] < PASS_MARK and not areas:
        areas.append("Review course progress")
    return ", ".join(areas) if areas else "Continue current progress"


def semester_sort_key(value: str) -> tuple[int, str]:
    match = re.search(r"\d+", value)
    return (int(match.group()) if match else 10**9, value.casefold())


def subject_frame(data: pd.DataFrame) -> pd.DataFrame:
    rows = [
        {
            "student_id": record["student_id"],
            "student_name": record["student_name"],
            "class_name": record["class_name"],
            "semester": record["semester"],
            "subject": subject,
            "marks": marks,
        }
        for record in data.to_dict("records")
        for subject, marks in record["subject_marks"].items()
    ]
    return pd.DataFrame(rows, columns=["student_id", "student_name", "class_name", "semester", "subject", "marks"])


@st.cache_resource
def _train_model(data: pd.DataFrame) -> tuple[RandomForestRegressor, dict[str, float]]:
    features = data[FEATURE_COLUMNS]
    target = data["final_score"]
    groups = data["student_id"]
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    train_indices, test_indices = next(splitter.split(features, target, groups=groups))
    model = RandomForestRegressor(
        n_estimators=200,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1,
    )
    model.fit(features.iloc[train_indices], target.iloc[train_indices])
    predictions = model.predict(features.iloc[test_indices])
    absolute_errors = np.abs(target.iloc[test_indices].to_numpy() - predictions)
    metrics = {
        "mae": float(mean_absolute_error(target.iloc[test_indices], predictions)),
        "rmse": float(np.sqrt(mean_squared_error(target.iloc[test_indices], predictions))),
        "r2": float(r2_score(target.iloc[test_indices], predictions)),
        "error_90": float(np.quantile(absolute_errors, 0.9)),
    }
    model.fit(features, target)
    return model, metrics


def train_model(data: pd.DataFrame) -> tuple[RandomForestRegressor, dict[str, float]]:
    model_data = data[["student_id", *FEATURE_COLUMNS, "final_score"]].copy()
    return _train_model(model_data)


def make_pdf_report(title: str, data: pd.DataFrame) -> bytes:
    output = BytesIO()
    document = SimpleDocTemplate(
        output,
        pagesize=landscape(A4),
        rightMargin=12 * mm,
        leftMargin=12 * mm,
        topMargin=12 * mm,
        bottomMargin=12 * mm,
    )
    styles = getSampleStyleSheet()
    title_style = styles["Title"]
    title_style.alignment = TA_CENTER
    story = [
        Paragraph(escape(title), title_style),
        Spacer(1, 5 * mm),
        Paragraph(
            f"Records: {len(data)} &nbsp;&nbsp; "
            f"Students: {data['student_id'].nunique()} &nbsp;&nbsp; "
            f"Average final score: {data['final_score'].mean():.1f} &nbsp;&nbsp; "
            f"Average attendance: {data['attendance_pct'].mean():.1f}%",
            styles["BodyText"],
        ),
        Spacer(1, 5 * mm),
    ]
    columns = [
        column
        for column in [
            "student_id",
            "student_name",
            "class_name",
            "semester",
            "attendance_pct",
            "final_score",
            "performance",
            "risk_flags",
            "support_areas",
        ]
        if column in data.columns
    ]
    headings = {
        "student_id": "Student ID",
        "student_name": "Name",
        "class_name": "Class",
        "semester": "Semester",
        "attendance_pct": "Attendance %",
        "final_score": "Final",
        "performance": "Band",
        "risk_flags": "Risk flags",
        "support_areas": "Suggested support",
    }
    table_data = [[headings[column] for column in columns]]
    for record in data[columns].fillna("").to_dict("records"):
        table_data.append(
            [
                f"{value:.1f}" if isinstance(value, (int, float, np.number)) else str(value)
                for value in record.values()
            ]
        )
    report_table = LongTable(table_data, repeatRows=1, hAlign="LEFT")
    report_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#15324b")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 7),
                ("LEADING", (0, 0), (-1, -1), 9),
                ("GRID", (0, 0), (-1, -1), 0.25, colors.HexColor("#dbe3eb")),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f1f5f9")]),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("LEFTPADDING", (0, 0), (-1, -1), 4),
                ("RIGHTPADDING", (0, 0), (-1, -1), 4),
            ]
        )
    )
    story.append(report_table)
    document.build(story)
    return output.getvalue()


st.set_page_config(
    page_title="Student Performance | Analytics",
    page_icon="📚",
    layout="wide",
)

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Geist:wght@400;500;600;700&family=Outfit:wght@400;500;600;700&display=swap');

    :root {
        --ink: #191c1b;
        --muted: #596360;
        --teal: #00433d;
        --teal-soft: #e6f1ee;
        --canvas: #f5f7f5;
        --line: #dbe3e0;
        --card: #ffffff;
    }

    html, body, [class*="css"] {
        font-family: "Geist", "Segoe UI", sans-serif;
        color: var(--ink);
    }

    [data-testid="stAppViewContainer"] {
        background: var(--canvas);
    }

    [data-testid="stHeader"] {
        height: 0;
        background: transparent;
    }

    [data-testid="stToolbar"],
    [data-testid="stSidebar"],
    [data-testid="stSidebarCollapsedControl"] {
        display: none;
    }

    [data-testid="stMainBlockContainer"] {
        max-width: 1480px;
        padding: 1rem clamp(1.2rem, 3.8vw, 3.5rem) 3rem !important;
    }

    .st-key-dashboard-header {
        margin-bottom: 0;
        padding: 8px 12px;
        border: 1px solid var(--line);
        border-radius: 13px;
        background: var(--card);
    }

    .brand-lockup {
        display: flex;
        align-items: center;
        gap: 14px;
        min-height: 58px;
        white-space: nowrap;
    }

    .brand-mark {
        display: grid;
        width: 48px;
        height: 48px;
        place-items: center;
        flex: 0 0 48px;
        border-radius: 12px;
        background: var(--teal);
        color: white;
    }

    .brand-title {
        color: var(--ink);
        font-family: "Outfit", "Segoe UI", sans-serif;
        font-size: 21px;
        font-weight: 600;
        letter-spacing: -0.35px;
        line-height: 1.15;
    }

    .brand-subtitle {
        margin-top: 3px;
        color: var(--muted);
        font-size: 13px;
        line-height: 1.25;
    }

    [data-testid="stSelectbox"] [data-baseweb="select"] > div {
        min-height: 42px;
        border-color: #c9d2ce;
        border-radius: 9px;
        background: var(--card);
    }

    [data-testid="stTabs"] {
        margin-top: 0.15rem;
    }

    [data-testid="stTabs"] [role="tablist"] {
        gap: clamp(0.3rem, 1.7vw, 1.6rem);
        border-bottom: 1px solid var(--line);
    }

    [data-testid="stTabs"] [data-testid="stTab"][role="tab"] {
        min-height: 52px;
        padding: 0.65rem 0.8rem;
        color: #49534f !important;
        border-bottom: 3px solid transparent !important;
        font-family: "Geist", "Segoe UI", sans-serif;
        font-size: 14px;
        font-weight: 500;
        white-space: nowrap;
    }

    [data-testid="stTabs"] [data-testid="stTab"][role="tab"][aria-selected="true"] {
        color: var(--teal) !important;
        border-bottom-color: var(--teal) !important;
        font-weight: 600;
    }

    [data-testid="stTabs"] [data-baseweb="tab-highlight"] {
        height: 3px;
        border-radius: 3px 3px 0 0;
        background: var(--teal) !important;
    }

    [data-testid="stMetric"] {
        min-height: 132px;
        padding: 20px 21px;
        border: 1px solid var(--line);
        border-radius: 13px;
        background: var(--card);
        box-shadow: 0 2px 7px rgba(20, 45, 37, 0.035);
    }

    [data-testid="stMetricLabel"] {
        color: var(--muted);
        font-size: 13px;
        font-weight: 500;
    }

    [data-testid="stMetricValue"] {
        color: var(--ink);
        font-family: "Outfit", "Segoe UI", sans-serif;
        font-size: clamp(1.55rem, 2.2vw, 2rem);
        font-weight: 600;
    }

    [data-testid="stPlotlyChart"],
    [data-testid="stDataFrame"] {
        overflow: hidden;
        border: 1px solid var(--line);
        border-radius: 13px;
        background: var(--card);
        box-shadow: 0 2px 7px rgba(20, 45, 37, 0.035);
    }

    [data-testid="stDataFrame"] {
        padding: 8px;
    }

    [data-testid="stDataFrame"] thead tr th {
        color: var(--teal);
        font-weight: 600;
    }

    [data-testid="stButton"] button,
    [data-testid="stDownloadButton"] button {
        min-height: 42px;
        border-radius: 9px;
        font-weight: 600;
    }

    [data-testid="stDownloadButton"] button {
        border-color: var(--teal);
        background: var(--teal);
        color: white;
    }

    [data-testid="stButton"] button[kind="primary"] {
        border-color: var(--teal);
        background: var(--teal);
        color: white;
    }

    [data-testid="stTextInput"] input,
    [data-testid="stNumberInput"] input,
    [data-testid="stTextArea"] textarea {
        border-radius: 8px;
    }

    h1, h2, h3 {
        color: var(--ink);
        font-family: "Outfit", "Segoe UI", sans-serif;
        letter-spacing: -0.25px;
    }

    h2 {
        font-size: 23px;
        font-weight: 600;
    }

    h3 {
        font-size: 18px;
        font-weight: 600;
    }

    [data-testid="stCaptionContainer"] {
        color: var(--muted);
    }

    @media (max-width: 850px) {
        [data-testid="stMainBlockContainer"] {
            padding-right: 1rem;
            padding-left: 1rem;
        }

        .brand-title {
            font-size: 18px;
        }

        .brand-mark {
            width: 42px;
            height: 42px;
            flex-basis: 42px;
        }

        [data-testid="stTabs"] [role="tablist"] {
            gap: 0.15rem;
            overflow-x: auto;
        }

        [data-testid="stTabs"] [data-testid="stTab"][role="tab"] {
            padding-right: 0.55rem;
            padding-left: 0.55rem;
            font-size: 12px;
        }
    }

    @media (min-width: 560px) {
        .st-key-dashboard-header [data-testid="stHorizontalBlock"] {
            flex-wrap: nowrap !important;
        }

        .st-key-dashboard-header [data-testid="stColumn"] {
            min-width: 0 !important;
        }

        .st-key-dashboard-header .brand-lockup {
            gap: 9px;
        }

        .st-key-dashboard-header .brand-mark {
            width: 38px;
            height: 38px;
            flex-basis: 38px;
        }

        .st-key-dashboard-header .brand-title {
            font-size: 15px;
        }

        .st-key-dashboard-header .brand-subtitle {
            font-size: 11px;
        }

        .st-key-dashboard-header [data-testid="stSelectbox"] [data-baseweb="select"] * {
            font-size: 12px !important;
        }

        .st-key-dashboard-header [data-testid="stSelectbox"] [data-baseweb="select"] > div {
            padding-right: 0.35rem;
            padding-left: 0.35rem;
        }

        .st-key-dashboard-header [data-testid="stDownloadButton"] button {
            padding-right: 0.4rem;
            padding-left: 0.4rem;
            font-size: 11px;
        }
    }
    </style>
    """,
    unsafe_allow_html=True,
)

initialize_database()
saved_records = load_saved_records()

with st.container(key="dashboard-header"):
    header_brand, header_cohort, header_semester, header_export = st.columns(
        [2.0, 1.1, 1.1, 1.0],
        vertical_alignment="center",
    )
    with header_brand:
        st.markdown(
            """
            <div class="brand-lockup">
                <div class="brand-mark" aria-hidden="true">
                    <svg width="27" height="27" viewBox="0 0 24 24" fill="none"
                         xmlns="http://www.w3.org/2000/svg">
                        <path d="M2.5 9.2 12 4l9.5 5.2L12 14.4 2.5 9.2Z"
                              stroke="white" stroke-width="1.8" stroke-linejoin="round"/>
                        <path d="M6.5 11.6v5.1c3.4 2.6 7.6 2.6 11 0v-5.1M21.5 9.5v5"
                              stroke="white" stroke-width="1.8" stroke-linecap="round"
                              stroke-linejoin="round"/>
                    </svg>
                </div>
                <div>
                    <div class="brand-title">Meridian Academic</div>
                    <div class="brand-subtitle">Student Analytics</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    data = saved_records.copy()
    classes = sorted(data["class_name"].dropna().unique()) if not data.empty else []
    with header_cohort:
        selected_cohort = st.selectbox(
            "Cohort",
            ["All", *classes],
            label_visibility="collapsed",
            key="header_cohort",
        )

    semesters = (
        sorted(data["semester"].dropna().unique(), key=semester_sort_key)
        if not data.empty
        else []
    )
    with header_semester:
        selected_semester = st.selectbox(
            "Semester",
            ["All semesters", *semesters],
            label_visibility="collapsed",
            key="header_semester",
        )

    if selected_cohort != "All":
        data = data.loc[data["class_name"] == selected_cohort].copy()
    if selected_semester != "All semesters":
        data = data.loc[data["semester"] == selected_semester].copy()

    if not data.empty:
        data = add_analytics(data)
    with header_export:
        export_data = data.drop(
            columns=["performance", "risk_flags", "support_areas"],
            errors="ignore",
        )
        semester_slug = (
            re.sub(r"[^a-zA-Z0-9_-]+", "_", selected_semester).strip("_").lower()
            if selected_semester != "All semesters"
            else "all_semesters"
        )
        st.download_button(
            "↓ Export",
            data=export_data.to_csv(index=False).encode("utf-8"),
            file_name=f"student_performance_{semester_slug}.csv",
            mime="text/csv",
            width="stretch",
            type="primary",
            disabled=export_data.empty,
        )

dashboard_tab, management_tab, analysis_tab, prediction_tab, risk_tab, reports_tab = st.tabs(
    [
        "▦  Dashboard",
        "⇧  Data Management",
        "⌁  Performance Analysis",
        "✦  Prediction",
        "⚑  At-Risk Students",
        "▤  Reports",
    ]
)

with dashboard_tab:
    if data.empty:
        st.info("No saved records yet. Import a CSV or Excel file in Data Management to begin.")
    else:
        total_students = int(data["student_id"].nunique())
        average_score = float(data["final_score"].mean())
        average_attendance = float(data["attendance_pct"].mean())
        pass_count = int((data["final_score"] >= PASS_MARK).sum())
        fail_count = len(data) - pass_count
        kpis = st.columns(5)
        kpis[0].metric("Registered students", f"{total_students:,}")
        kpis[1].metric("Average academic marks", f"{average_score:.1f} / 100")
        kpis[2].metric("Overall attendance", f"{average_attendance:.1f}%")
        kpis[3].metric("Pass records", f"{pass_count:,}", help="Semester records with a final score of at least 50.")
        kpis[4].metric("Fail records", f"{fail_count:,}", help="Semester records with a final score below 50.")

        left, right = st.columns(2)
        with left:
            band_order = ["At risk", "Needs support", "Satisfactory", "Excellent"]
            overview = (
                data.groupby("performance", as_index=False)
                .size()
                .rename(columns={"size": "Records"})
            )
            overview["performance"] = pd.Categorical(
                overview["performance"], categories=band_order, ordered=True
            )
            overview = overview.sort_values("performance")
            chart = px.bar(
                overview,
                x="performance",
                y="Records",
                color="performance",
                title="Performance overview",
                color_discrete_map={
                    "At risk": "#e76f51",
                    "Needs support": "#f4a261",
                    "Satisfactory": "#2a9d8f",
                    "Excellent": "#457b9d",
                },
                labels={"performance": "Performance band"},
            )
            chart.update_layout(showlegend=False)
            st.plotly_chart(chart, width="stretch")
        with right:
            semester_overview = (
                data.groupby("semester", as_index=False)
                .agg(
                    Average=("final_score", "mean"),
                    Students=("student_id", "nunique"),
                    Records=("final_score", "size"),
                )
            )
            semester_overview = semester_overview.sort_values(
                "semester", key=lambda values: values.map(semester_sort_key)
            )
            semester_overview["Average"] = semester_overview["Average"].round(1)
            if len(semester_overview) > 1:
                chart = px.line(
                    semester_overview,
                    x="semester",
                    y="Average",
                    markers=True,
                    text="Average",
                    title="Average marks by semester",
                    labels={
                        "semester": "Semester",
                        "Average": "Average final score",
                        "Students": "Students",
                        "Records": "Records",
                    },
                    hover_data=["Students", "Records"],
                )
                chart.update_traces(
                    line={"color": "#00433d", "width": 3},
                    marker={"size": 10, "color": "#00433d"},
                    texttemplate="%{text:.1f}",
                    textposition="top center",
                )
            else:
                chart = px.bar(
                    semester_overview,
                    x="semester",
                    y="Average",
                    text="Average",
                    title="Average marks by semester",
                    labels={
                        "semester": "Semester",
                        "Average": "Average final score",
                        "Students": "Students",
                        "Records": "Records",
                    },
                    hover_data=["Students", "Records"],
                    color_discrete_sequence=["#00433d"],
                )
                chart.update_traces(
                    texttemplate="%{text:.1f}",
                    textposition="outside",
                )
            chart.update_layout(
                yaxis={"range": [0, 100], "title": "Average final score"},
                xaxis={"title": "Semester"},
                showlegend=False,
                margin={"t": 55, "b": 35, "l": 10, "r": 10},
            )
            st.plotly_chart(chart, width="stretch")
            if len(semester_overview) == 1:
                st.caption(
                    "Only one semester is available in this dataset. Add records for other semesters "
                    "to compare average marks over time."
                )
            with st.expander("Semester average details"):
                st.dataframe(
                    semester_overview.rename(
                        columns={
                            "semester": "Semester",
                            "Average": "Average final marks",
                            "Students": "Students",
                            "Records": "Academic records",
                        }
                    ),
                    hide_index=True,
                    width="stretch",
                )
        st.caption("Pass/fail totals are academic-record counts; a student with multiple semesters can appear more than once.")

with management_tab:
    st.subheader("Import academic records")
    if "import_success_message" in st.session_state:
        st.success(st.session_state.pop("import_success_message"))
    upload = st.file_uploader(
        "Choose a CSV or Excel file",
        type=["csv", "xlsx", "xls"],
        key="records_upload",
        help="Headers are matched case-insensitively. Repeated subject rows for a student/semester are combined.",
    )
    st.caption(
        "Required: student ID, attendance, study hours, internal marks, "
        "assignment marks, previous score, and final score. Common header variations "
        "such as Roll No, Attendance %, Study Hours, Midterm, Assignment, and Exam Score are recognized. "
        "Optional: student_name, class_name, semester, subject_marks (JSON), "
        "a subject + marks pair, or subject-specific marks columns such as marks_mathematics. "
        "CSV delimiters and UTF-8/Windows text encodings are detected automatically."
    )
    template = pd.DataFrame(columns=REQUIRED_COLUMNS).to_csv(index=False).encode("utf-8")
    st.download_button(
        "Download CSV template",
        data=template,
        file_name="student_import_template.csv",
        mime="text/csv",
    )
    if upload is not None:
        try:
            raw_upload = read_uploaded_file(upload)
        except (
            UnicodeDecodeError,
            pd.errors.ParserError,
            OSError,
            ValueError,
            ImportError,
            KeyError,
        ) as error:
            st.error(f"Could not read the uploaded file: {error}")
        else:
            imported, validation_error = validate_data(raw_upload)
            if validation_error:
                st.error(validation_error)
            else:
                assert imported is not None
                duplicate_rows = len(raw_upload) - len(imported)
                st.success(
                    f"File is ready: {len(raw_upload):,} input rows will produce "
                    f"{len(imported):,} student/semester records."
                )
                if duplicate_rows:
                    st.info(
                        f"{duplicate_rows:,} repeated student/semester row(s) will be consolidated. "
                        "Numeric marks are averaged and subject marks are merged."
                    )
                with st.expander("Preview uploaded rows", expanded=False):
                    st.dataframe(raw_upload.head(10), hide_index=True, width="stretch")
                    st.caption(f"Showing up to 10 of {len(raw_upload):,} input rows.")
                with st.expander("Preview records to be saved", expanded=False):
                    preview = imported.drop(columns=["subject_marks"]).head(10)
                    st.dataframe(preview, hide_index=True, width="stretch")
                if st.button("Validate and save import", type="primary"):
                    try:
                        save_records(imported.to_dict("records"))
                    except sqlite3.Error as error:
                        st.error(f"Could not save the imported records: {error}")
                    else:
                        if duplicate_rows:
                            st.session_state["import_success_message"] = (
                                f"Saved or updated {len(imported):,} semester record(s) from "
                                f"{len(raw_upload):,} rows. Repeated rows were consolidated."
                            )
                        else:
                            st.session_state["import_success_message"] = (
                                f"Saved or updated {len(imported):,} semester record(s)."
                            )
                        st.rerun()

    st.divider()
    st.subheader("Saved student records")
    management_records = load_saved_records()
    if management_records.empty:
        st.info("No saved records yet. Import a CSV or Excel file above to add student data.")
    else:
        display_records = management_records.drop(columns=["subject_marks"]).rename(
            columns={
                "student_id": "Student ID",
                "student_name": "Name",
                "class_name": "Class",
                "semester": "Semester",
                "attendance_pct": "Attendance (%)",
                "study_hours_per_week": "Study hours / week",
                "internal_marks": "Internal marks",
                "assignment_score": "Assignment",
                "previous_score": "Previous score",
                "final_score": "Final score",
            }
        )
        st.dataframe(display_records, hide_index=True, width="stretch")
        delete_id = st.selectbox(
            "Delete a student's profile and all semester records",
            sorted(management_records["student_id"].unique()),
            key="delete_student_id",
        )
        confirm_delete = st.checkbox(
            f"Confirm permanent deletion of {delete_id}",
            key=f"confirm_delete_{delete_id}",
        )
        if st.button("Delete student", disabled=not confirm_delete):
            try:
                delete_student(delete_id)
            except sqlite3.Error as error:
                st.error(f"Could not delete the student: {error}")
            else:
                st.success(f"Deleted {delete_id} and its academic records.")
                st.rerun()

with analysis_tab:
    st.subheader("Academic performance analysis")
    if data.empty:
        st.info("Import student records to see academic analysis.")
    else:
        subjects = subject_frame(data)
        if subjects.empty:
            st.info("No subject marks found. Include subject marks in an import to enable subject analysis.")
        else:
            subject_summary = (
                subjects.groupby("subject", as_index=False)
                .agg(Average=("marks", "mean"), Students=("student_id", "nunique"))
                .sort_values("Average")
            )
            chart = px.bar(
                subject_summary,
                x="subject",
                y="Average",
                color="Average",
                title="Subject-wise average marks",
                labels={"subject": "Subject", "Average": "Average marks"},
                color_continuous_scale="Teal",
            )
            chart.update_layout(coloraxis_showscale=False)
            st.plotly_chart(chart, width="stretch")

        left, right = st.columns(2)
        with left:
            chart = px.scatter(
                data,
                x="attendance_pct",
                y="final_score",
                color="class_name",
                hover_name="student_name",
                title="Attendance and final marks",
                labels={"attendance_pct": "Attendance (%)", "final_score": "Final score"},
            )
            st.plotly_chart(chart, width="stretch")
        with right:
            chart = px.scatter(
                data,
                x="study_hours_per_week",
                y="final_score",
                color="semester",
                hover_name="student_name",
                title="Study hours and final marks",
                labels={"study_hours_per_week": "Study hours / week", "final_score": "Final score"},
            )
            st.plotly_chart(chart, width="stretch")

        internal_summary = (
            data.groupby("semester", as_index=False)
            .agg(
                Internal=("internal_marks", "mean"),
                Assignments=("assignment_score", "mean"),
                Final=("final_score", "mean"),
            )
            .sort_values("semester", key=lambda values: values.map(semester_sort_key))
        )
        chart = px.line(
            internal_summary,
            x="semester",
            y=["Internal", "Assignments", "Final"],
            markers=True,
            title="Internal assessment and final marks by semester",
            labels={"value": "Average marks", "semester": "Semester", "variable": "Assessment"},
        )
        st.plotly_chart(chart, width="stretch")

with prediction_tab:
    st.subheader("Student performance prediction")
    if data.empty:
        st.info("Add or select student records before training the prediction model.")
    elif len(data) < 10 or data["student_id"].nunique() < 5:
        st.warning("Add at least 10 semester records across 5 students to train and evaluate the model.")
    else:
        model, metrics = train_model(data)
        metric_columns = st.columns(4)
        metric_columns[0].metric("Holdout MAE", f"{metrics['mae']:.1f} points")
        metric_columns[1].metric("Holdout RMSE", f"{metrics['rmse']:.1f} points")
        metric_columns[2].metric("Holdout R²", f"{metrics['r2']:.2f}")
        metric_columns[3].metric("90th percentile error", f"±{metrics['error_90']:.1f} points")
        st.caption(
            "Evaluation holds out students rather than semester rows. The displayed error range is the "
            "90th percentile of absolute errors on that holdout; it is an empirical guide, not a guarantee."
        )
        importance = pd.DataFrame(
            {"Factor": FEATURE_COLUMNS, "Importance": model.feature_importances_}
        ).sort_values("Importance")
        chart = px.bar(
            importance,
            x="Importance",
            y="Factor",
            orientation="h",
            title="Factors contributing to model estimates",
            color="Importance",
            color_continuous_scale="Teal",
        )
        chart.update_layout(coloraxis_showscale=False)
        st.plotly_chart(chart, width="stretch")

        st.markdown("#### Estimate a student's expected score")
        with st.form("prediction_form"):
            columns = st.columns(2)
            attendance_prediction = columns[0].number_input(
                "Attendance (%)", 0.0, 100.0, 75.0, 1.0
            )
            study_prediction = columns[1].number_input(
                "Study hours per week", 0.0, 168.0, 10.0, 1.0
            )
            internal_prediction = columns[0].number_input(
                "Internal marks", 0.0, 100.0, 65.0, 1.0
            )
            assignment_prediction = columns[1].number_input(
                "Assignment score", 0.0, 100.0, 65.0, 1.0
            )
            previous_prediction = columns[0].number_input(
                "Previous score", 0.0, 100.0, 65.0, 1.0
            )
            prediction_id = columns[1].text_input("Student ID (optional)")
            submitted = st.form_submit_button("Predict performance", type="primary")
        if submitted:
            prediction_input = pd.DataFrame(
                [
                    {
                        "attendance_pct": attendance_prediction,
                        "study_hours_per_week": study_prediction,
                        "internal_marks": internal_prediction,
                        "assignment_score": assignment_prediction,
                        "previous_score": previous_prediction,
                    }
                ],
                columns=FEATURE_COLUMNS,
            )
            score = float(np.clip(model.predict(prediction_input)[0], 0, 100))
            low_estimate = max(0, score - metrics["error_90"])
            high_estimate = min(100, score + metrics["error_90"])
            st.metric("Expected final score", f"{score:.1f} / 100")
            st.write(
                f"Performance category: **{performance_category(score)}** · "
                f"Empirical holdout range: **{low_estimate:.1f}–{high_estimate:.1f}**"
            )
            if prediction_id.strip():
                st.caption(f"Estimate for {prediction_id.strip()}")
            if score < PASS_MARK:
                st.warning("This estimate is below the pass mark; consider timely academic support.")

with risk_tab:
    st.subheader("Students who may need academic support")
    if data.empty:
        st.info("Import student records to identify support needs.")
    else:
        risk_records = data.loc[data["risk_flags"] != "No current flags"].copy()
        risk_records = risk_records.sort_values(
            ["final_score", "attendance_pct"], ascending=[True, True]
        )
        if risk_records.empty:
            st.success("No current records meet the support indicators.")
        else:
            st.caption(
                "Flags use transparent indicators: final marks below 50, attendance below 75%, "
                "or a decline of more than 5 marks from the previous score."
            )
            st.dataframe(
                risk_records[
                    [
                        "student_id",
                        "student_name",
                        "class_name",
                        "semester",
                        "final_score",
                        "attendance_pct",
                        "risk_flags",
                        "support_areas",
                    ]
                ].rename(
                    columns={
                        "student_id": "Student ID",
                        "student_name": "Name",
                        "class_name": "Class",
                        "semester": "Semester",
                        "final_score": "Final score",
                        "attendance_pct": "Attendance (%)",
                        "risk_flags": "Risk indicators",
                        "support_areas": "Suggested support areas",
                    }
                ),
                hide_index=True,
                width="stretch",
            )

with reports_tab:
    st.subheader("Generate student and class reports")
    if data.empty:
        st.info("Import student records before generating reports.")
    else:
        report_type = st.selectbox(
            "Report type",
            ["Class performance", "Individual student", "Subject-wise"],
        )
        report_data = data.copy()
        report_title = report_type
        if report_type == "Class performance":
            classes = sorted(report_data["class_name"].unique())
            selected_class = st.selectbox("Class / section", classes)
            report_data = report_data.loc[report_data["class_name"] == selected_class]
            report_title = f"Class Performance · {selected_class}"
        elif report_type == "Individual student":
            students = sorted(
                report_data[["student_id", "student_name"]]
                .drop_duplicates()
                .itertuples(index=False, name=None),
                key=lambda student: (student[1], student[0]),
            )
            student_labels = {
                f"{name} ({student_id})": student_id for student_id, name in students
            }
            selected_student = st.selectbox("Student", list(student_labels))
            student_id = student_labels[selected_student]
            report_data = report_data.loc[report_data["student_id"] == student_id].copy()
            report_title = f"Student Report · {selected_student}"
        else:
            available_subjects = sorted(
                {subject for marks in report_data["subject_marks"] for subject in marks}
            )
            if not available_subjects:
                st.warning("No subject marks are available in the selected dataset.")
                report_data = report_data.iloc[0:0]
            else:
                selected_subject = st.selectbox("Subject", available_subjects)
                subject_rows = subject_frame(report_data)
                subject_rows = subject_rows.loc[subject_rows["subject"] == selected_subject]
                report_data = report_data.merge(
                    subject_rows[["student_id", "semester", "marks"]],
                    on=["student_id", "semester"],
                    how="inner",
                )
                report_data["final_score"] = report_data["marks"]
                report_data["performance"] = report_data["final_score"].map(performance_category)
                report_data["risk_flags"] = report_data.apply(
                    lambda row: ", ".join(
                        flag
                        for flag, condition in [
                            ("Low subject marks", row["final_score"] < PASS_MARK),
                            ("Poor attendance", row["attendance_pct"] < ATTENDANCE_WARNING),
                        ]
                        if condition
                    )
                    or "No current flags",
                    axis=1,
                )
                report_data["support_areas"] = report_data.apply(
                    lambda row: ", ".join(
                        area
                        for area, condition in [
                            ("Subject review", row["final_score"] < 60),
                            ("Attendance follow-up", row["attendance_pct"] < ATTENDANCE_WARNING),
                        ]
                        if condition
                    )
                    or "Continue subject progress",
                    axis=1,
                )
                report_title = f"Subject Report · {selected_subject}"

        st.markdown(f"**{report_title}** — {len(report_data)} record(s)")
        if not report_data.empty:
            st.dataframe(
                report_data.drop(columns=["subject_marks"], errors="ignore"),
                hide_index=True,
                width="stretch",
            )
            export_data = report_data.drop(columns=["subject_marks"], errors="ignore").copy()
            csv_data = export_data.to_csv(index=False).encode("utf-8")
            file_stem = re.sub(r"[^a-zA-Z0-9_-]+", "_", report_title).strip("_").lower()
            download_columns = st.columns(2)
            download_columns[0].download_button(
                "Download CSV report",
                data=csv_data,
                file_name=f"{file_stem or 'student_report'}.csv",
                mime="text/csv",
            )
            try:
                pdf_data = make_pdf_report(report_title, export_data)
            except (ValueError, KeyError, TypeError) as error:
                st.error(f"Could not generate the PDF report: {error}")
            else:
                download_columns[1].download_button(
                    "Download PDF report",
                    data=pdf_data,
                    file_name=f"{file_stem or 'student_report'}.pdf",
                    mime="application/pdf",
                )

st.divider()
st.caption(
    "Predictions and risk indicators are estimates to support timely academic intervention, "
    "not definitive measures of student ability or the sole basis for educational decisions."
)
