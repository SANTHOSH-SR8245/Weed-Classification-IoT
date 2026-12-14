
import re
import sqlite3
from pathlib import Path
from functools import wraps

from flask import (
    Blueprint, render_template, request,
    redirect, url_for, flash, session
)
from werkzeug.security import generate_password_hash, check_password_hash

auth = Blueprint("auth", __name__)

BASE_DIR = Path(__file__).resolve().parent
AUTH_DB = BASE_DIR / "database" / "weed_predictions.db"


def get_auth_db():
    conn = sqlite3.connect(AUTH_DB)
    conn.row_factory = sqlite3.Row
    return conn


def init_auth_db():
    AUTH_DB.parent.mkdir(parents=True, exist_ok=True)

    with get_auth_db() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                full_name TEXT NOT NULL,
                email TEXT NOT NULL UNIQUE,
                password_hash TEXT NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)
        conn.commit()


def valid_password(password):
    if len(password) < 8:
        return False

    if not re.search(r"[A-Z]", password):
        return False

    if not re.search(r"[a-z]", password):
        return False

    if not re.search(r"[0-9]", password):
        return False

    if not re.search(r"[^A-Za-z0-9]", password):
        return False

    return True


@auth.route("/register", methods=["GET", "POST"])
def register():

    if session.get("user_id"):
        return redirect(url_for("home"))

    if request.method == "POST":

        full_name = request.form.get("full_name", "").strip()
        email = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "")
        confirm_password = request.form.get("confirm_password", "")

        if not full_name or not email or not password:
            flash("Please fill in all fields.", "error")

        elif not re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+", email):
            flash("Please enter a valid email address.", "error")

        elif not valid_password(password):
            flash(
                "Password must have 8 characters, uppercase, lowercase, "
                "number and special character.",
                "error"
            )

        elif password != confirm_password:
            flash("Passwords do not match.", "error")

        else:
            password_hash = generate_password_hash(password)

            try:
                with get_auth_db() as conn:
                    conn.execute("""
                        INSERT INTO users
                        (full_name, email, password_hash)
                        VALUES (?, ?, ?)
                    """, (full_name, email, password_hash))
                    conn.commit()

                flash("Account created successfully! Please login.", "success")
                return redirect(url_for("auth.login"))

            except sqlite3.IntegrityError:
                flash("This email is already registered.", "error")

    return render_template("register.html")


@auth.route("/login", methods=["GET", "POST"])
def login():

    if session.get("user_id"):
        return redirect(url_for("home"))

    if request.method == "POST":

        email = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "")

        with get_auth_db() as conn:
            user = conn.execute(
                "SELECT * FROM users WHERE email = ?",
                (email,)
            ).fetchone()

        if user and check_password_hash(user["password_hash"], password):

            session.clear()
            session["user_id"] = user["id"]
            session["user_name"] = user["full_name"]
            session["user_email"] = user["email"]

            flash("Welcome back!", "success")
            return redirect(url_for("home"))

        flash("Invalid email or password.", "error")

    return render_template("login.html")


@auth.route("/logout", methods=["POST"])
def logout():

    session.clear()
    flash("You have logged out successfully.", "success")

    return redirect(url_for("auth.login"))


def login_required(view):

    @wraps(view)
    def wrapped_view(*args, **kwargs):

        if not session.get("user_id"):
            flash("Please login to continue.", "error")
            return redirect(url_for("auth.login"))

        return view(*args, **kwargs)

    return wrapped_view
