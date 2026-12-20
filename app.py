import hmac
import json
import os
import secrets
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv
from flask import (
    Flask,
    abort,
    g,
    redirect,
    render_template,
    request,
    session,
    url_for,
)

from judge import JudgeError, evaluate_responses

ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT / ".env")

app = Flask(__name__)
app.config.update(
    SECRET_KEY=os.getenv("SECRET_KEY") or secrets.token_hex(32),
    MAX_CONTENT_LENGTH=512 * 1024,
    SESSION_COOKIE_HTTPONLY=True,
    SESSION_COOKIE_SAMESITE="Lax",
    TRUSTED_HOSTS=["localhost", "127.0.0.1"],
)

DATABASE = Path(app.instance_path) / "evalpulse.db"
FIELDS = ("prompt", "reference_context", "response_a", "response_b")
MAX_FIELD_LENGTH = 20_000

CRITERIA = (
    ("grounding", "Grounding"),
    ("correctness", "Correctness"),
    ("instruction_following", "Instruction following"),
)


def get_db():
    if "db" not in g:
        g.db = sqlite3.connect(DATABASE, timeout=10)
        g.db.row_factory = sqlite3.Row
    return g.db


@app.teardown_appcontext
def close_db(exception=None):
    db = g.pop("db", None)
    if db is not None:
        db.close()


def init_db():
    DATABASE.parent.mkdir(parents=True, exist_ok=True)
    with app.app_context():
        db = get_db()
        db.execute(
            """
            CREATE TABLE IF NOT EXISTS evaluations (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                prompt TEXT NOT NULL,
                reference_context TEXT NOT NULL DEFAULT '',
                response_a TEXT NOT NULL,
                response_b TEXT NOT NULL,
                scores_json TEXT NOT NULL,
                winner TEXT NOT NULL CHECK (winner IN ('A', 'B', 'Tie')),
                justification TEXT NOT NULL,
                model_used TEXT NOT NULL
            )
            """
        )
        db.commit()


def csrf_token():
    if "csrf_token" not in session:
        session["csrf_token"] = secrets.token_urlsafe(32)
    return session["csrf_token"]


@app.context_processor
def template_helpers():
    return {
        "csrf_token": csrf_token,
        "criteria": CRITERIA,
        "max_field_length": MAX_FIELD_LENGTH,
        "judge_provider": os.getenv("JUDGE_PROVIDER", "groq").lower(),
        "fallback_enabled": (
            os.getenv("JUDGE_FALLBACK", "false").lower()
            in {"true", "1", "yes"}
        ),
    }


@app.after_request
def security_headers(response):
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "no-referrer"
    response.headers["Cache-Control"] = "no-store"
    return response


def empty_inputs():
    return {field: "" for field in FIELDS}


@app.route("/", methods=["GET", "POST"])
def index():
    inputs = empty_inputs()

    if request.method == "GET":
        return render_template("index.html", inputs=inputs)

    inputs = {
        field: request.form.get(field, "")
        for field in FIELDS
    }

    submitted_token = request.form.get("csrf_token", "")
    expected_token = session.get("csrf_token", "")

    if (
        not expected_token
        or not hmac.compare_digest(submitted_token, expected_token)
    ):
        return render_template(
            "index.html",
            inputs=inputs,
            error="Your session expired. Please submit the form again.",
        ), 400

    for field in ("prompt", "response_a", "response_b"):
        if not inputs[field].strip():
            return render_template(
                "index.html",
                inputs=inputs,
                error="Prompt, Response A, and Response B are required.",
            ), 400

    if any(len(value) > MAX_FIELD_LENGTH for value in inputs.values()):
        return render_template(
            "index.html",
            inputs=inputs,
            error=f"Each field must contain at most {MAX_FIELD_LENGTH:,} characters.",
        ), 400

    try:
        result, model_used = evaluate_responses(**inputs)
    except JudgeError as exc:
        return render_template(
            "index.html",
            inputs=inputs,
            error=str(exc),
        ), 502

    try:
        db = get_db()
        cursor = db.execute(
            """
            INSERT INTO evaluations (
                created_at, prompt, reference_context,
                response_a, response_b, scores_json,
                winner, justification, model_used
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
                inputs["prompt"],
                inputs["reference_context"],
                inputs["response_a"],
                inputs["response_b"],
                json.dumps(result, ensure_ascii=False),
                result["winner"],
                result["justification"],
                model_used,
            ),
        )
        db.commit()
        evaluation_id = cursor.lastrowid
    except sqlite3.Error:
        get_db().rollback()
        app.logger.exception("Could not save evaluation.")
        return render_template(
            "index.html",
            inputs=inputs,
            result=result,
            model_used=model_used,
            error="Evaluation completed, but SQLite could not save it.",
        ), 500

    # Redirect prevents a browser refresh from repeating the API call.
    return redirect(
        url_for("evaluation_detail", evaluation_id=evaluation_id)
    )


@app.get("/history")
def history():
    try:
        page = max(1, int(request.args.get("page", "1")))
    except ValueError:
        page = 1

    page_size = 20
    db = get_db()

    total = db.execute(
        "SELECT COUNT(*) FROM evaluations"
    ).fetchone()[0]

    pages = max(1, (total + page_size - 1) // page_size)
    page = min(page, pages)

    evaluations = db.execute(
        """
        SELECT id, created_at, prompt, winner, model_used
        FROM evaluations
        ORDER BY id DESC
        LIMIT ? OFFSET ?
        """,
        (page_size, (page - 1) * page_size),
    ).fetchall()

    return render_template(
        "history.html",
        evaluations=evaluations,
        total=total,
        page=page,
        pages=pages,
    )


@app.get("/evaluations/<int:evaluation_id>")
def evaluation_detail(evaluation_id):
    evaluation = get_db().execute(
        "SELECT * FROM evaluations WHERE id = ?",
        (evaluation_id,),
    ).fetchone()

    if evaluation is None:
        abort(404)

    return render_template(
        "index.html",
        inputs={field: evaluation[field] for field in FIELDS},
        result=json.loads(evaluation["scores_json"]),
        model_used=evaluation["model_used"],
        evaluation=evaluation,
        readonly=True,
    )


@app.errorhandler(413)
def too_large(error):
    return render_template(
        "index.html",
        inputs=empty_inputs(),
        error="Request too large. Please shorten your inputs and try again.",
    ), 413


@app.errorhandler(404)
def not_found(error):
    return render_template(
        "index.html",
        inputs=empty_inputs(),
        error="That evaluation does not exist.",
    ), 404


init_db()

if __name__ == "__main__":
    # Local-only development application. No public binding or debugger.
    app.run(host="127.0.0.1", port=5000, debug=False)