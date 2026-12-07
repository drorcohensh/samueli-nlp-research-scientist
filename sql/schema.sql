-- Simplified clinical schema from the assignment (PostgreSQL).
-- Column types are not given in the brief; these are the assumed types.

CREATE TABLE patients (
    patient_id  INTEGER PRIMARY KEY,
    birth_date  DATE,
    sex         TEXT
);

CREATE TABLE visits (
    visit_id     INTEGER PRIMARY KEY,
    patient_id   INTEGER NOT NULL REFERENCES patients (patient_id),
    visit_date   DATE,
    department   TEXT,
    provider_id  INTEGER
);

CREATE TABLE diagnoses (
    diagnosis_id  INTEGER PRIMARY KEY,
    visit_id      INTEGER NOT NULL REFERENCES visits (visit_id),
    icd10_code    TEXT,
    description   TEXT
);

-- patient_id is nullable on purpose: real medication feeds sometimes carry only
-- the visit. Query 3 resolves the patient through the visit in that case.
CREATE TABLE medications (
    med_id      INTEGER PRIMARY KEY,
    patient_id  INTEGER REFERENCES patients (patient_id),
    visit_id    INTEGER REFERENCES visits (visit_id),
    drug_name   TEXT,
    start_date  DATE,
    end_date    DATE,
    dose_mg     NUMERIC
);

CREATE TABLE notes (
    note_id     INTEGER PRIMARY KEY,
    visit_id    INTEGER NOT NULL REFERENCES visits (visit_id),
    note_text   TEXT,
    created_at  TIMESTAMP
);

-- Indexes that support the queries in queries.sql.
CREATE INDEX idx_visits_patient_date   ON visits (patient_id, visit_date, visit_id);
CREATE INDEX idx_visits_dept_norm_date ON visits (lower(btrim(department)), visit_date);
CREATE INDEX idx_diagnoses_visit       ON diagnoses (visit_id);
CREATE INDEX idx_medications_patient   ON medications (patient_id);
CREATE INDEX idx_notes_visit_created   ON notes (visit_id, created_at DESC, note_id DESC);
