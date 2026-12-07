-- =============================================================================
-- Part 3.1 — SQL (PostgreSQL)
-- Schema: see schema.sql. Tested on PostgreSQL 16 against the edge-case
-- fixture in tests/sql/fixture.sql (tests/test_sql.py).
--
-- General assumptions
--   A1. visit_date is a DATE. Year filters use a half-open range
--       [2025-01-01, 2026-01-01). This is correct for DATE and TIMESTAMP alike,
--       can use an index (unlike EXTRACT(YEAR ...)), and keeps 31 Dec 2025
--       23:59 inside the year.
--   A2. Department labels are free text, so they are compared after trimming
--       and lower-casing ('Neurology', 'neurology ', 'NEUROLOGY' are one
--       department). schema.sql has a matching expression index. Sub-specialty
--       labels such as 'Pediatric Neurology' are NOT merged; that would need a
--       department mapping table agreed with the data owners.
--   A3. Ties are broken deterministically (by id), so the same data always
--       returns the same rows.
-- =============================================================================


-- name: q1_neurology_patients_2025
-- Q1. Number of distinct patients with at least one Neurology visit in 2025.
--     COUNT(DISTINCT ...) because a patient with several visits counts once.
SELECT COUNT(DISTINCT v.patient_id) AS n_patients
FROM visits AS v
WHERE lower(btrim(v.department)) = 'neurology'
  AND v.visit_date >= DATE '2025-01-01'
  AND v.visit_date <  DATE '2026-01-01';


-- name: q2_first_visit_per_patient
-- Q2. For every patient: the date and department of their first-ever visit.
--   * "Every patient" -> start from patients and LEFT JOIN, so patients with no
--     visits are returned with NULLs instead of disappearing.
--   * Several visits on the same first date -> the lowest visit_id wins (A3).
--   * Visits with a NULL visit_date are ignored (they cannot be "first").
--   ROW_NUMBER() ranks each patient's visits (earliest first) and rn = 1 keeps
--   exactly one visit, so date and department come from the SAME visit; taking
--   MIN(visit_date) and joining back would duplicate rows on ties.
WITH ranked_visits AS (
    SELECT v.patient_id,
           v.visit_id,
           v.visit_date,
           v.department,
           ROW_NUMBER() OVER (PARTITION BY v.patient_id
                              ORDER BY v.visit_date, v.visit_id) AS rn
    FROM visits AS v
    WHERE v.visit_date IS NOT NULL
)
SELECT p.patient_id,
       fv.visit_id    AS first_visit_id,
       fv.visit_date  AS first_visit_date,
       fv.department  AS first_visit_department
FROM patients AS p
LEFT JOIN ranked_visits AS fv
       ON fv.patient_id = p.patient_id
      AND fv.rn = 1
ORDER BY p.patient_id;

-- name: q3_parkinsons_without_levodopa
-- Q3. Patients with a Parkinson's diagnosis (ICD-10 G20) who were NEVER
--     prescribed a levodopa-containing drug.
--   * G20 match: the code is normalised (upper-case, dot removed) and matched
--     as a prefix, so 'G20', 'g20', 'G20.A1' and 'G20A1' all count (ICD-10-CM
--     added G20 sub-codes in FY2024). G21.x (secondary parkinsonism) does not.
--   * "Never" -> NOT EXISTS over the whole medication history, with no date
--     filter. NOT IN is avoided on purpose: a single NULL in the subquery makes
--     NOT IN return no rows at all.
--   * A medication row with a NULL patient_id is attributed through its visit
--     (COALESCE), so it still counts as a prescription.
--   * Drug matching follows the brief (ILIKE '%levodopa%'). Limitation: brand
--     names without the generic name ('Sinemet', 'Madopar', 'Stalevo') and
--     'L-DOPA' are missed; in production I would match against a curated
--     ingredient list or RxNorm ingredient codes instead.
SELECT DISTINCT v.patient_id
FROM diagnoses AS d
JOIN visits    AS v ON v.visit_id = d.visit_id
WHERE upper(replace(btrim(d.icd10_code), '.', '')) LIKE 'G20%'
  AND NOT EXISTS (
        SELECT 1
        FROM medications AS m
        LEFT JOIN visits AS mv ON mv.visit_id = m.visit_id
        WHERE COALESCE(m.patient_id, mv.patient_id) = v.patient_id
          AND m.drug_name ILIKE '%levodopa%'
  )
ORDER BY v.patient_id;


-- name: q4_avg_diagnoses_per_visit_2025
-- Q4. Per department, the average number of diagnoses recorded per visit in 2025.
--   * The denominator is ALL 2025 visits, including visits with no diagnosis
--     (they count as 0). An INNER JOIN would drop them and inflate the average,
--     so diagnoses are LEFT JOINed and counted per visit first.
--   * Every diagnosis row counts ("recorded"). If the same code can be entered
--     twice on one visit and that should count once, use
--     COUNT(DISTINCT d.icd10_code) instead.
--   * Departments are normalised as in A2.
WITH visit_dx AS (
    SELECT v.visit_id,
           lower(btrim(v.department)) AS department,
           COUNT(d.diagnosis_id)      AS n_diagnoses
    FROM visits AS v
    LEFT JOIN diagnoses AS d ON d.visit_id = v.visit_id
    WHERE v.visit_date >= DATE '2025-01-01'
      AND v.visit_date <  DATE '2026-01-01'
    GROUP BY v.visit_id, lower(btrim(v.department))
)
SELECT department,
       COUNT(*)                    AS n_visits,
       SUM(n_diagnoses)            AS n_diagnoses,
       ROUND(AVG(n_diagnoses), 2)  AS avg_diagnoses_per_visit
FROM visit_dx
GROUP BY department
ORDER BY department;


-- name: q5_latest_note_per_visit
-- Q5. Exactly one row per visit: the most recent note by created_at.
--   * DISTINCT ON keeps the first row of each visit_id in ORDER BY order.
--   * Equal created_at -> the higher note_id wins (A3).
--   * A NULL created_at is sorted last, so it only wins when a visit has no
--     timestamped note (the visit still gets exactly one row).
--   * Only visits that have at least one note are returned.
--   Portable equivalent: ROW_NUMBER() OVER (PARTITION BY visit_id
--   ORDER BY created_at DESC NULLS LAST, note_id DESC) = 1.
SELECT DISTINCT ON (n.visit_id)
       n.visit_id,
       n.note_id,
       n.created_at,
       n.note_text
FROM notes AS n
ORDER BY n.visit_id, n.created_at DESC NULLS LAST, n.note_id DESC;
