# Student Performance Analytics

A Python and Streamlit dashboard for managing academic records, analyzing subject and semester trends, identifying students who may need support, and estimating final scores from historical indicators.

## Run locally

1. Create and activate a virtual environment.
2. Install dependencies:

   ```powershell
   pip install -r requirements.txt
   ```

3. Start the dashboard:

   ```powershell
   streamlit run app.py
   ```

The app starts with no student records and displays only records saved in its local SQLite database. Import a CSV or Excel file in **Data Management** to populate the dashboard. Imported records persist in `student_performance.db` beside `app.py`; a blank CSV template is available for preparing your own data.

## CSV format

CSV and Excel (`.xlsx` or `.xls`) imports need student ID, attendance, study hours, internal marks, assignment marks, previous score, and final score columns. Headers are normalized case-insensitively and common alternatives are recognized (for example `Roll No`, `Attendance %`, `Study Hours`, `Midterm`, `Assignment`, and `Exam Score`). CSV delimiter and UTF-8/Windows text encoding are detected automatically. A downloadable CSV template is available in the Student data tab.

Uploads are previewed and validated before the save button is enabled. Missing numeric cells can be filled from another row for the same student and semester; a required mark that is missing from every row is reported. Percent signs are accepted for percentage fields. If a file is rejected, the error lists its detected headers to make column corrections easier.

| Column | Description | Valid values |
| --- | --- | --- |
| `student_id` | Student identifier | Non-empty text |
| `attendance_pct` | Attendance percentage | 0–100 |
| `study_hours_per_week` | Weekly study hours | 0–168 |
| `internal_marks` | Internal assessment marks | 0–100 |
| `assignment_score` | Assignment marks | 0–100 |
| `previous_score` | Previous examination score | 0–100 |
| `final_score` | Historical final score used as the prediction target | 0–100 |

Optional columns are `student_name`, `class_name`, and `semester`. Subject scores can be provided in a `subject_marks` JSON column (for example `{"Mathematics": 82, "Science": 76}`), separate `marks_mathematics` / `subject_science` columns, or one `subject` plus `marks` column. Repeated rows for the same student and semester are consolidated: valid numeric values are averaged and subject marks are merged. The import preview reports the input row count and the records that will be saved. Importing a student/semester already in the database updates that record.

The dashboard header filters your saved records by cohort and semester. Use **All semesters** or choose one semester; the filter applies to dashboard analysis, reports, and the top-level CSV export. Each exported record includes its semester value. Student data can only be added or updated by importing a validated CSV/Excel file; the same student/semester record is updated on re-import. The six dashboard modules provide school-wide KPIs, uploaded-record management, subject/attendance/assessment/study-hour and semester analysis, model predictions with an empirical holdout error range, transparent at-risk indicators with suggested support areas, and downloadable individual/class/subject CSV and PDF reports. The prediction model requires at least 10 semester records across 5 students.

The local database is created automatically. Keep `student_performance.db` to retain records between runs; back it up separately as needed.

Predictions are estimates intended to support timely academic intervention. They should not be treated as definitive measures of student ability or used as the sole basis for decisions.
