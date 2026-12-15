-- FOR REVIEW. NOT RUN. What uploading backend/tests/data/ordyn_upload_test.csv to SPC_APP.DEV would write.
-- The app's upload route (POST /api/v1/readings/csv, app/db/repo.py) sends these as parameterised statements, in one transaction with read-only SELECTs
-- before and after. Values are written out here so that they can be read. Role SPC_ADMIN, schema SPC_APP.DEV. No DELETE is run: nothing exists yet for
-- machine ORDYN_TEST / tag ORDYN_UPLOAD_CHECK (checked read-only), and the upload is sent without replace=true.

-- 1. one new parameter (every other column stays NULL; PARAM_ID is numbered by Snowflake)
-- Add the new test parameter to the parameter table, with only its machine and tag.
INSERT INTO SPC_APP.DEV.DIM_PARAMETER (MACHINE_ID, TAG) VALUES ('ORDYN_TEST', 'ORDYN_UPLOAD_CHECK');

-- 2. the 40 readings of the file
-- Add the readings of the file to the uploaded readings table, with their machine, tag, time, value, quality and product.
INSERT INTO SPC_APP.DEV.UPLOADED_READINGS (MACHINE_ID, TAG, TS, VALUE, QUALITY, PRODUCT_ID) VALUES
  -- Reading 1: the time is 2026-01-02 08:00:00 and the value is 49.808.
  ('ORDYN_TEST', 'ORDYN_UPLOAD_CHECK', '2026-01-02 08:00:00', 49.808, 192, 'P1'),
  -- Reading 2: the time is 2026-01-02 08:01:00 and the value is 50.938.
  ('ORDYN_TEST', 'ORDYN_UPLOAD_CHECK', '2026-01-02 08:01:00', 50.938, 192, 'P1'),
  -- Reading 3: the time is 2026-01-02 08:02:00 and the value is 48.812.
  ('ORDYN_TEST', 'ORDYN_UPLOAD_CHECK', '2026-01-02 08:02:00', 48.812, 192, 'P1'),
  -- Reading 4: the time is 2026-01-02 08:03:00 and the value is 48.575.
  ('ORDYN_TEST', 'ORDYN_UPLOAD_CHECK', '2026-01-02 08:03:00', 48.575, 192, 'P1'),
  -- Reading 5: the time is 2026-01-02 08:04:00 and the value is 49.244.
  ('ORDYN_TEST', 'ORDYN_UPLOAD_CHECK', '2026-01-02 08:04:00', 49.244, 192, 'P1'),
  -- Reading 6: the time is 2026-01-02 08:05:00 and the value is 50.344.
  ('ORDYN_TEST', 'ORDYN_UPLOAD_CHECK', '2026-01-02 08:05:00', 50.344, 192, 'P1'),
  -- Reading 7: the time is 2026-01-02 08:06:00 and the value is 49.543.
  ('ORDYN_TEST', 'ORDYN_UPLOAD_CHECK', '2026-01-02 08:06:00', 49.543, 192, 'P1'),
  -- Reading 8: the time is 2026-01-02 08:07:00 and the value is 51.057.
  ('ORDYN_TEST', 'ORDYN_UPLOAD_CHECK', '2026-01-02 08:07:00', 51.057, 192, 'P1'),
  -- Reading 9: the time is 2026-01-02 08:08:00 and the value is 50.134.
  ('ORDYN_TEST', 'ORDYN_UPLOAD_CHECK', '2026-01-02 08:08:00', 50.134, 192, 'P1'),
  -- Reading 10: the time is 2026-01-02 08:09:00 and the value is 50.505.
  ('ORDYN_TEST', 'ORDYN_UPLOAD_CHECK', '2026-01-02 08:09:00', 50.505, 192, 'P1'),
  -- Reading 11: the time is 2026-01-02 08:10:00 and the value is 50.12.
  ('ORDYN_TEST', 'ORDYN_UPLOAD_CHECK', '2026-01-02 08:10:00', 50.12, 192, 'P1'),
  -- Reading 12: the time is 2026-01-02 08:11:00 and the value is 50.33.
  ('ORDYN_TEST', 'ORDYN_UPLOAD_CHECK', '2026-01-02 08:11:00', 50.33, 192, 'P1'),
  -- Reading 13: the time is 2026-01-02 08:12:00 and the value is 50.29.
  ('ORDYN_TEST', 'ORDYN_UPLOAD_CHECK', '2026-01-02 08:12:00', 50.29, 192, 'P1'),
  -- Reading 14: the time is 2026-01-02 08:13:00 and the value is 47.791.
  ('ORDYN_TEST', 'ORDYN_UPLOAD_CHECK', '2026-01-02 08:13:00', 47.791, 192, 'P1'),
  -- Reading 15: the time is 2026-01-02 08:14:00 and the value is 50.124.
  ('ORDYN_TEST', 'ORDYN_UPLOAD_CHECK', '2026-01-02 08:14:00', 50.124, 192, 'P1'),
  -- Reading 16: the time is 2026-01-02 08:15:00 and the value is 50.746.
  ('ORDYN_TEST', 'ORDYN_UPLOAD_CHECK', '2026-01-02 08:15:00', 50.746, 192, 'P1'),
  -- Reading 17: the time is 2026-01-02 08:16:00 and the value is 49.823.
  ('ORDYN_TEST', 'ORDYN_UPLOAD_CHECK', '2026-01-02 08:16:00', 49.823, 192, 'P1'),
  -- Reading 18: the time is 2026-01-02 08:17:00 and the value is 50.391.
  ('ORDYN_TEST', 'ORDYN_UPLOAD_CHECK', '2026-01-02 08:17:00', 50.391, 192, 'P1'),
  -- Reading 19: the time is 2026-01-02 08:18:00 and the value is 49.242.
  ('ORDYN_TEST', 'ORDYN_UPLOAD_CHECK', '2026-01-02 08:18:00', 49.242, 192, 'P1'),
  -- Reading 20: the time is 2026-01-02 08:19:00 and the value is 49.428.
  ('ORDYN_TEST', 'ORDYN_UPLOAD_CHECK', '2026-01-02 08:19:00', 49.428, 192, 'P1'),
  -- Reading 21: the time is 2026-01-02 08:20:00 and the value is 50.999.
  ('ORDYN_TEST', 'ORDYN_UPLOAD_CHECK', '2026-01-02 08:20:00', 50.999, 192, 'P1'),
  -- Reading 22: the time is 2026-01-02 08:21:00 and the value is 48.293.
  ('ORDYN_TEST', 'ORDYN_UPLOAD_CHECK', '2026-01-02 08:21:00', 48.293, 192, 'P1'),
  -- Reading 23: the time is 2026-01-02 08:22:00 and the value is 49.969.
  ('ORDYN_TEST', 'ORDYN_UPLOAD_CHECK', '2026-01-02 08:22:00', 49.969, 192, 'P1'),
  -- Reading 24: the time is 2026-01-02 08:23:00 and the value is 49.133.
  ('ORDYN_TEST', 'ORDYN_UPLOAD_CHECK', '2026-01-02 08:23:00', 49.133, 192, 'P1'),
  -- Reading 25: the time is 2026-01-02 08:24:00 and the value is 50.045.
  ('ORDYN_TEST', 'ORDYN_UPLOAD_CHECK', '2026-01-02 08:24:00', 50.045, 192, 'P1'),
  -- Reading 26: the time is 2026-01-02 08:25:00 and the value is 49.166.
  ('ORDYN_TEST', 'ORDYN_UPLOAD_CHECK', '2026-01-02 08:25:00', 49.166, 192, 'P1'),
  -- Reading 27: the time is 2026-01-02 08:26:00 and the value is 51.031.
  ('ORDYN_TEST', 'ORDYN_UPLOAD_CHECK', '2026-01-02 08:26:00', 51.031, 192, 'P1'),
  -- Reading 28: the time is 2026-01-02 08:27:00 and the value is 51.711.
  ('ORDYN_TEST', 'ORDYN_UPLOAD_CHECK', '2026-01-02 08:27:00', 51.711, 192, 'P1'),
  -- Reading 29: the time is 2026-01-02 08:28:00 and the value is 50.193.
  ('ORDYN_TEST', 'ORDYN_UPLOAD_CHECK', '2026-01-02 08:28:00', 50.193, 192, 'P1'),
  -- Reading 30: the time is 2026-01-02 08:29:00 and the value is 51.55.
  ('ORDYN_TEST', 'ORDYN_UPLOAD_CHECK', '2026-01-02 08:29:00', 51.55, 192, 'P1'),
  -- Reading 31: the time is 2026-01-02 08:30:00 and the value is 54.9.
  ('ORDYN_TEST', 'ORDYN_UPLOAD_CHECK', '2026-01-02 08:30:00', 54.9, 192, 'P1'),
  -- Reading 32: the time is 2026-01-02 08:31:00 and the value is 50.291.
  ('ORDYN_TEST', 'ORDYN_UPLOAD_CHECK', '2026-01-02 08:31:00', 50.291, 192, 'P1'),
  -- Reading 33: the time is 2026-01-02 08:32:00 and the value is 48.861.
  ('ORDYN_TEST', 'ORDYN_UPLOAD_CHECK', '2026-01-02 08:32:00', 48.861, 192, 'P1'),
  -- Reading 34: the time is 2026-01-02 08:33:00 and the value is 49.786.
  ('ORDYN_TEST', 'ORDYN_UPLOAD_CHECK', '2026-01-02 08:33:00', 49.786, 192, 'P1'),
  -- Reading 35: the time is 2026-01-02 08:34:00 and the value is 49.759.
  ('ORDYN_TEST', 'ORDYN_UPLOAD_CHECK', '2026-01-02 08:34:00', 49.759, 192, 'P1'),
  -- Reading 36: the time is 2026-01-02 08:35:00 and the value is 51.677.
  ('ORDYN_TEST', 'ORDYN_UPLOAD_CHECK', '2026-01-02 08:35:00', 51.677, 192, 'P1'),
  -- Reading 37: the time is 2026-01-02 08:36:00 and the value is 50.005.
  ('ORDYN_TEST', 'ORDYN_UPLOAD_CHECK', '2026-01-02 08:36:00', 50.005, 192, 'P1'),
  -- Reading 38: the time is 2026-01-02 08:37:00 and the value is 49.988.
  ('ORDYN_TEST', 'ORDYN_UPLOAD_CHECK', '2026-01-02 08:37:00', 49.988, 192, 'P1'),
  -- Reading 39: the time is 2026-01-02 08:38:00 and the value is 49.645.
  ('ORDYN_TEST', 'ORDYN_UPLOAD_CHECK', '2026-01-02 08:38:00', 49.645, 192, 'P1'),
  -- Reading 40: the time is 2026-01-02 08:39:00 and the value is 51.702.
  ('ORDYN_TEST', 'ORDYN_UPLOAD_CHECK', '2026-01-02 08:39:00', 51.702, 192, 'P1');

-- 3. after the upload succeeds, one audit row (its own transaction). EVENT_AT, the new PARAM_ID inside DETAILS and QUERY_ID are only known when it runs.
-- Add one row to the audit log, which records that the upload happened.
INSERT INTO SPC_APP.DEV.AUDIT_LOG (EVENT_AT, ACTOR, ACTOR_ROLE, ACTION, ENTITY_TYPE, ENTITY_ID, DETAILS, QUERY_ID)
-- Fill in the time, the person, the role, the action and the item type, with no item id.
SELECT <time of the upload>, 'anonymous', 'none', 'READINGS_UPLOAD', 'READINGS', NULL,
       -- Add the details as JSON: the number of rows loaded, whether data was replaced, and the new parameter.
       PARSE_JSON('{"rows_loaded": 40, "replace": false, "parameters": [{"param_id": <new id>, "machine_id": "ORDYN_TEST", "tag": "ORDYN_UPLOAD_CHECK"}]}'), <query id>;

-- The view SPC_APP.DEV.V_MEASUREMENT is not changed; it will show 40 more rows.
