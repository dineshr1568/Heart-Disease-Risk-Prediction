from flask import Flask, render_template, request, redirect, session, flash
import sqlite3
import pickle
import numpy as np
import os
from werkzeug.security import generate_password_hash, check_password_hash
from functools import wraps

app = Flask(__name__)
app.secret_key = os.environ.get("SECRET_KEY", "cardioai-dev-secret-change-in-prod-2025")

import warnings
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    saved = pickle.load(open("model.pkl", "rb"))
    model    = saved['model']
    FEATURES = saved['features']   # ["cp","thalach","exang","oldpeak","ca","thal","chol"]

# ─── RUN TOKEN — forces login on every server restart ──────────────────────────
RUN_TOKEN = os.urandom(16).hex()

# ─── AUTH DECORATOR ────────────────────────────────────────────────────────────
def login_required(f):
    @wraps(f)
    def decorated(*args, **kwargs):
        if 'user' not in session or session.get('run_token') != RUN_TOKEN:
            session.clear()
            return redirect('/login')
        return f(*args, **kwargs)
    return decorated

# ─── DATABASE ──────────────────────────────────────────────────────────────────
def get_db():
    conn = sqlite3.connect("users.db")
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    conn = get_db()
    conn.execute("""
        CREATE TABLE IF NOT EXISTS users (
            username TEXT PRIMARY KEY,
            password TEXT
        )
    """)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS history (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            username    TEXT,
            name        TEXT,
            cp REAL, thalach REAL, exang REAL, oldpeak REAL, ca REAL, thal REAL, chol REAL,
            result      TEXT,
            confidence  REAL,
            explanation TEXT,
            created_at  DATETIME DEFAULT CURRENT_TIMESTAMP
        )
    """)
    conn.commit()
    conn.close()

init_db()

# ─── CLINICAL EXPLANATION ─────────────────────────────────────────────────────
def get_rich_explanation(values, result):
    cp, thalach, exang, oldpeak, ca, thal, chol = values

    cp_labels  = {0:"Typical Angina", 1:"Atypical Angina", 2:"Non-Anginal Pain", 3:"Asymptomatic"}
    thal_labels= {0:"Normal", 1:"Fixed Defect", 2:"Reversible Defect", 3:"Reversible Defect"}
    findings   = []

    # Chest Pain Type
    cp_int = int(cp)
    if cp_int == 3:
        cp_s, cp_n = "danger", "Asymptomatic chest pain is the highest-risk type. No felt pain despite underlying disease often signals advanced coronary blockages."
    elif cp_int == 0:
        cp_s, cp_n = "warning", "Typical Angina: chest tightness during exertion, relieved by rest. Classic sign of reduced coronary blood flow."
    elif cp_int == 1:
        cp_s, cp_n = "info", "Atypical Angina: discomfort not following the classic pattern. Can still indicate cardiac involvement."
    else:
        cp_s, cp_n = "ok", "Non-Anginal Pain: not characteristic of cardiac origin. Less associated with coronary artery disease."
    findings.append({"label":"Chest Pain Type", "value":"{} — {}".format(cp_int, cp_labels.get(cp_int,"?")), "status":cp_s, "note":cp_n})

    # Max Heart Rate
    if thalach < 100:
        hr_s, hr_n = "danger", "Very Low Max Heart Rate ({} bpm). Strong marker of severely reduced cardiac reserve and possible coronary insufficiency.".format(int(thalach))
    elif thalach < 120:
        hr_s, hr_n = "danger", "Low Max Heart Rate ({} bpm). Indicates the heart cannot adequately increase output under stress — a red flag.".format(int(thalach))
    elif thalach < 140:
        hr_s, hr_n = "warning", "Below-Average Max Heart Rate ({} bpm). Slightly reduced cardiac response to demand; worth monitoring.".format(int(thalach))
    elif thalach <= 170:
        hr_s, hr_n = "ok", "Normal Max Heart Rate ({} bpm). Heart responds well to physical demand.".format(int(thalach))
    else:
        hr_s, hr_n = "ok", "Good Max Heart Rate ({} bpm). Excellent cardiac output capacity.".format(int(thalach))
    findings.append({"label":"Max Heart Rate", "value":"{} bpm".format(int(thalach)), "status":hr_s, "note":hr_n})

    # Exercise Angina
    if int(exang) == 1:
        ex_s, ex_n = "danger", "Exercise-Induced Angina PRESENT. Chest pain triggered by physical activity is a direct sign of coronary artery narrowing."
    else:
        ex_s, ex_n = "ok", "No exercise-induced angina. Heart tolerates physical exertion without pain, suggesting adequate coronary blood flow."
    findings.append({"label":"Exercise Angina", "value":"Yes" if int(exang)==1 else "No", "status":ex_s, "note":ex_n})

    # ST Depression (oldpeak)
    if oldpeak >= 3.0:
        op_s, op_n = "danger", "Severe ST Depression ({:.1f} mm). Significant electrocardiographic sign of myocardial ischemia — the heart muscle is being starved of oxygen.".format(oldpeak)
    elif oldpeak >= 2.0:
        op_s, op_n = "danger", "High ST Depression ({:.1f} mm). Clinically significant — suggests substantial ischemia during stress.".format(oldpeak)
    elif oldpeak >= 1.0:
        op_s, op_n = "warning", "Moderate ST Depression ({:.1f} mm). Borderline abnormal; may indicate mild ischemia under exertion.".format(oldpeak)
    elif oldpeak > 0:
        op_s, op_n = "info", "Mild ST Depression ({:.1f} mm). Slight deviation; in context of other findings this may warrant monitoring.".format(oldpeak)
    else:
        op_s, op_n = "ok", "No ST Depression (0 mm). Normal electrocardiographic response to stress — no ischemia detected."
    findings.append({"label":"ST Depression (Oldpeak)", "value":"{:.1f} mm".format(oldpeak), "status":op_s, "note":op_n})

    # Major Vessels (ca)
    ca_int = int(ca)
    if ca_int >= 3:
        ca_s, ca_n = "danger", "{} major vessels with significant narrowing. Most of the coronary arteries are compromised — high risk of acute cardiac event.".format(ca_int)
    elif ca_int == 2:
        ca_s, ca_n = "danger", "2 major vessels narrowed. Multi-vessel disease substantially raises the risk of heart attack."
    elif ca_int == 1:
        ca_s, ca_n = "warning", "1 major vessel with significant narrowing. Single-vessel disease detected; medical management and monitoring required."
    else:
        ca_s, ca_n = "ok", "No major vessel narrowing detected. Coronary arteries appear unobstructed."
    findings.append({"label":"Major Vessels Narrowed", "value":"{} vessel(s)".format(ca_int), "status":ca_s, "note":ca_n})

    # Thalassemia (thal)
    thal_int = int(thal)
    thal_lbl = thal_labels.get(thal_int, "Unknown")
    if thal_int in [2, 3]:
        thal_s, thal_n = "danger", "Reversible Defect on thallium scan. A reversible perfusion defect means areas of the heart receive insufficient blood during stress but recover at rest — classic ischemia sign."
    elif thal_int == 1:
        thal_s, thal_n = "warning", "Fixed Defect on thallium scan. Indicates a region of the heart with permanently reduced blood supply — consistent with a prior infarct."
    else:
        thal_s, thal_n = "ok", "Normal thallium stress test. Blood flow to all heart regions appears adequate under both stress and rest conditions."
    findings.append({"label":"Thallium Stress Test (Thal)", "value":thal_lbl, "status":thal_s, "note":thal_n})

    # Cholesterol
    if chol >= 300:
        ch_s, ch_n = "danger", "Very High Cholesterol ({} mg/dL). Active plaque buildup in coronary arteries. Immediate dietary and possible pharmacological intervention needed.".format(int(chol))
    elif chol >= 240:
        ch_s, ch_n = "danger", "High Cholesterol ({} mg/dL). Significantly exceeds safe threshold — excess LDL deposits in arterial walls.".format(int(chol))
    elif chol >= 200:
        ch_s, ch_n = "warning", "Borderline High Cholesterol ({} mg/dL). Approaching the risk zone. Dietary changes and monitoring advised.".format(int(chol))
    else:
        ch_s, ch_n = "ok", "Desirable Cholesterol ({} mg/dL). Minimal risk of arterial plaque buildup from cholesterol.".format(int(chol))
    findings.append({"label":"Cholesterol", "value":"{} mg/dL".format(int(chol)), "status":ch_s, "note":ch_n})

    # Summary
    danger_count  = sum(1 for f in findings if f["status"] == "danger")
    warning_count = sum(1 for f in findings if f["status"] == "warning")

    if result == "High Risk":
        if danger_count >= 3:
            summary = "Multiple critical risk factors are present including electrocardiographic changes, vessel narrowing, and perfusion defects. This patient presents strong clinical indicators of significant coronary artery disease. Immediate cardiology referral and diagnostic workup (ECG, stress test, angiography) are strongly recommended."
        elif danger_count >= 1:
            summary = "At least one critical cardiac risk factor is present. This profile warrants prompt medical evaluation, further diagnostic testing, and active lifestyle intervention."
        else:
            summary = "A combination of borderline values across multiple cardiac parameters collectively elevates risk. A preventive cardiology consultation and repeat testing are advisable."
    else:
        if danger_count == 0 and warning_count == 0:
            summary = "All cardiac parameters are within healthy ranges. Current risk appears low. Maintain a heart-healthy lifestyle — regular exercise, balanced diet, no smoking — and routine checkups every 1–2 years."
        elif warning_count >= 1 or danger_count >= 1:
            summary = "Overall prediction is low risk, but one or more parameters are approaching or in elevated ranges. Preventive action now — dietary changes, exercise, and monitoring — can sustain low cardiac risk long-term."
        else:
            summary = "Current cardiac risk is low. Continue monitoring key indicators annually."

    return findings, summary


# ─── HELPERS ───────────────────────────────────────────────────────────────────
def validate_predict_input(form):
    errors = []
    def num(key, lo, hi, label):
        try:
            v = float(form.get(key, ''))
            if not (lo <= v <= hi): errors.append(f"{label} must be between {lo} and {hi}.")
        except ValueError: errors.append(f"{label} must be a number.")
    num('thalach', 50, 250, 'Max Heart Rate')
    num('oldpeak', 0,  10,  'ST Depression')
    num('chol',    50, 700, 'Cholesterol')
    try:
        if int(form.get('cp',   -1)) not in [0,1,2,3]: errors.append("Select a valid chest pain type.")
        if int(form.get('exang',-1)) not in [0,1]:      errors.append("Select exercise angina option.")
        if int(form.get('ca',   -1)) not in [0,1,2,3,4]:errors.append("Select major vessels value.")
        if int(form.get('thal', -1)) not in [0,1,2,3]:  errors.append("Select a valid thal value.")
    except ValueError: errors.append("Please fill all dropdown fields.")
    return errors

def get_stats(username):
    conn = get_db()
    rows = conn.execute("SELECT result FROM history WHERE username=?", (username,)).fetchall()
    conn.close()
    total     = len(rows)
    high_risk = sum(1 for r in rows if r['result'] == 'High Risk')
    return total, high_risk, total - high_risk

# ─── ROUTES ────────────────────────────────────────────────────────────────────
@app.route('/')
def index():
    return redirect('/splash')

@app.route('/splash')
def splash():
    return render_template("splash.html")

@app.route('/login', methods=['GET','POST'])
def login():
    if request.method == 'POST':
        u = request.form.get('username','').strip()
        p = request.form.get('password','')
        if not u or not p:
            flash("Please enter both username and password.", "danger")
            return render_template("login.html")
        conn = get_db()
        user = conn.execute("SELECT * FROM users WHERE username=?", (u,)).fetchone()
        conn.close()
        if user and check_password_hash(user['password'], p):
            session['user']      = u
            session['run_token'] = RUN_TOKEN
            return redirect('/dashboard')
        flash("Invalid username or password.", "danger")
    return render_template("login.html")

@app.route('/register', methods=['GET','POST'])
def register():
    if request.method == 'POST':
        u  = request.form.get('username','').strip()
        p  = request.form.get('password','')
        p2 = request.form.get('confirm_password','')
        if not u or not p:
            flash("All fields are required.", "danger")
        elif len(u) < 3:
            flash("Username must be at least 3 characters.", "danger")
        elif len(p) < 6:
            flash("Password must be at least 6 characters.", "danger")
        elif p != p2:
            flash("Passwords do not match.", "danger")
        else:
            conn = get_db()
            try:
                conn.execute("INSERT INTO users VALUES (?,?)", (u, generate_password_hash(p)))
                conn.commit()
                session['user']      = u
                session['run_token'] = RUN_TOKEN
                flash("Welcome, {}! Account created successfully.".format(u), "success")
                return redirect('/dashboard')
            except Exception:
                flash("Username already exists.", "danger")
            finally:
                conn.close()
    return render_template("register.html")

@app.route('/dashboard')
@login_required
def home():
    total, high_risk, low_risk = get_stats(session['user'])
    return render_template("dashboard.html",
        username=session['user'],
        total=total, high_risk=high_risk, low_risk=low_risk)

@app.route('/predict', methods=['POST'])
@login_required
def predict():
    name = request.form.get('name','').strip()
    if not name:
        flash("Patient name is required.", "danger")
        return redirect('/dashboard')
    errors = validate_predict_input(request.form)
    if errors:
        for e in errors: flash(e, "danger")
        return redirect('/dashboard')

    values = [
        float(request.form['cp']),
        float(request.form['thalach']),
        float(request.form['exang']),
        float(request.form['oldpeak']),
        float(request.form['ca']),
        float(request.form['thal']),
        float(request.form['chol']),
    ]
    arr        = np.array(values).reshape(1, -1)
    prediction = model.predict(arr)[0]
    proba      = model.predict_proba(arr)[0]
    confidence = round(float(max(proba)) * 100, 1)
    result     = "High Risk" if prediction == 1 else "Low Risk"

    findings, summary = get_rich_explanation(values, result)

    conn = get_db()
    conn.execute("""
        INSERT INTO history (username,name,cp,thalach,exang,oldpeak,ca,thal,chol,result,confidence,explanation)
        VALUES (?,?,?,?,?,?,?,?,?,?,?,?)
    """, (session['user'], name, *values, result, confidence, summary))
    conn.commit()
    conn.close()

    session['last_result'] = {
        'name':       name,
        'result':     result,
        'confidence': confidence,
        'summary':    summary,
        'patient_age': None,
        'values':     values,
        'findings':   findings,
    }
    return redirect('/result')

@app.route('/result')
@login_required
def result_page():
    data = session.get('last_result')
    if not data:
        flash("No prediction found. Please run an assessment first.", "danger")
        return redirect('/dashboard')
    total, high_risk, low_risk = get_stats(session['user'])
    return render_template("result.html",
        username=session['user'], data=data,
        total=total, high_risk=high_risk, low_risk=low_risk)

@app.route('/history')
@login_required
def history():
    conn = get_db()
    rows = conn.execute("""
        SELECT name, cp, thalach, exang, oldpeak, ca, thal, chol,
               result, confidence, explanation, created_at
        FROM history WHERE username=? ORDER BY id DESC
    """, (session['user'],)).fetchall()
    conn.close()
    total, high_risk, low_risk = get_stats(session['user'])
    return render_template("history.html",
        username=session['user'], data=rows,
        total=total, high_risk=high_risk, low_risk=low_risk)

@app.route('/logout')
def logout():
    session.clear()
    return redirect('/splash')

if __name__ == "__main__":
    app.run(debug=True)
