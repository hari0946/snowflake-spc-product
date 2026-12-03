-- FOR REVIEW. NOT RUN. Removes what the test upload added, by machine and tag (never by PARAM_ID, which might not be unique).
DELETE FROM SPC_APP.DEV.UPLOADED_READINGS WHERE MACHINE_ID = 'ORDYN_TEST' AND TAG = 'ORDYN_UPLOAD_CHECK';   -- expected: 40 rows
DELETE FROM SPC_APP.DEV.DIM_PARAMETER     WHERE MACHINE_ID = 'ORDYN_TEST' AND TAG = 'ORDYN_UPLOAD_CHECK';   -- expected: 1 row
-- The AUDIT_LOG row stays: it is the record that the upload happened. The automatic ID number that was used is not given back.
