-- Edge-case fixture for queries.sql. Expected results are in tests/test_sql.py.

INSERT INTO patients (patient_id, birth_date, sex) VALUES
    (1, '1950-01-01', 'M'),
    (2, '1960-02-02', 'F'),
    (3, '1970-03-03', 'M'),
    (4, '1980-04-04', 'F'),
    (5, '1990-05-05', 'M'),
    (6, '1955-06-06', 'F'),   -- no visits at all
    (7, '1965-07-07', 'M');

INSERT INTO visits (visit_id, patient_id, visit_date, department, provider_id) VALUES
    (1,  1, '2025-03-01', 'Neurology',  10),
    (2,  1, '2025-06-01', 'Neurology',  10),   -- same patient twice in 2025
    (3,  2, '2024-12-31', 'Neurology',  11),   -- just before 2025
    (4,  3, '2025-12-31', 'Neurology',  12),   -- last day of 2025
    (5,  4, '2026-01-01', 'Neurology',  12),   -- just after 2025
    (6,  5, '2025-05-05', 'neurology ', 13),   -- label variant
    (7,  2, '2025-02-02', 'Oncology',   14),
    (8,  3, '2023-01-10', 'Cardiology', 15),   -- first-visit tie (same date) ...
    (9,  3, '2023-01-10', 'Neurology',  16),   -- ... lower visit_id (8) wins
    (10, 7, '2025-07-07', 'Neurology',  10),
    (11, 7, '2025-07-08', 'Neurology',  10);

INSERT INTO diagnoses (diagnosis_id, visit_id, icd10_code, description) VALUES
    (1, 1,  'G20',    'Parkinson''s disease'),
    (2, 1,  'I10',    'Essential hypertension'),
    (3, 4,  'R51',    'Headache'),
    (4, 6,  'G21.0',  'Malignant neuroleptic syndrome'),   -- G21, not G20
    (5, 7,  'G20.A1', 'Parkinson''s disease without dyskinesia'),
    (6, 7,  'E11',    'Type 2 diabetes mellitus'),
    (7, 8,  'G20',    'Parkinson''s disease'),
    (8, 5,  'g20',    'Parkinson''s disease'),              -- lower-case code
    (9, 10, 'G20',    'Parkinson''s disease');

INSERT INTO medications (med_id, patient_id, visit_id, drug_name, start_date, end_date, dose_mg) VALUES
    (1, 1,    1,    'Carbidopa/Levodopa', '2025-03-01', '2025-09-01', 100),
    (2, 3,    8,    'Ropinirole',         '2023-01-10', NULL,         2),
    (3, NULL, 5,    'LEVODOPA',           '2026-01-01', NULL,         100),  -- NULL patient_id
    (4, 7,    NULL, 'levodopa',           '2025-07-07', NULL,         50);

INSERT INTO notes (note_id, visit_id, note_text, created_at) VALUES
    (1, 1, 'v1 draft',              '2025-03-01 10:00'),
    (2, 1, 'v1 final',              '2025-03-01 12:00'),   -- latest for visit 1
    (3, 2, 'v2 only note',          '2025-06-01 09:00'),
    (4, 4, 'v4 duplicate A',        '2025-12-31 08:00'),
    (5, 4, 'v4 duplicate B',        '2025-12-31 08:00'),   -- same time -> higher id
    (6, 6, 'v6 no timestamp',       NULL),
    (7, 6, 'v6 timestamped',        '2025-05-05 11:00'),   -- beats the NULL
    (8, 7, 'v7 only, no timestamp', NULL);
