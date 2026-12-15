-- DEV step 2. NOT YET APPROVED: do not run without approval.
-- Use the SPC_ADMIN role for everything below.
USE ROLE SPC_ADMIN;
-- Do not use any secondary roles, so only that role counts.
USE SECONDARY ROLES NONE;
-- Use the SPC_APP database.
USE DATABASE SPC_APP;      -- the view body uses DEV.<name>, exactly as the live view does

-- Add the control material column to the parameter table if it is missing.
ALTER TABLE SPC_APP.DEV.DIM_PARAMETER ADD COLUMN IF NOT EXISTS IS_CONTROL_MATERIAL BOOLEAN;
-- Add the expected drift column to the parameter table if it is missing.
ALTER TABLE SPC_APP.DEV.DIM_PARAMETER ADD COLUMN IF NOT EXISTS EXPECTED_DRIFT BOOLEAN;
-- Add the customer critical column to the parameter table if it is missing.
ALTER TABLE SPC_APP.DEV.DIM_PARAMETER ADD COLUMN IF NOT EXISTS IS_CUSTOMER_CRITICAL BOOLEAN;

-- Create the table of measurement corrections if it is missing.
CREATE TABLE IF NOT EXISTS SPC_APP.DEV.CTRL_MEASUREMENT_CORRECTION (
    -- Give it an automatic id, the measurement, the old value and the new value.
    CORRECTION_ID NUMBER AUTOINCREMENT, MEASUREMENT_ID NUMBER, ORIGINAL_VALUE FLOAT, NEW_VALUE FLOAT,
    -- Add the reason, who corrected it and when.
    REASON VARCHAR, CORRECTED_BY VARCHAR, CORRECTED_AT TIMESTAMP_NTZ);

-- Create the table of pre-control decisions if it is missing.
CREATE TABLE IF NOT EXISTS SPC_APP.DEV.CTRL_PRECONTROL_DECISION (
    -- Give it an automatic id, the parameter, the measurement and the time the decision is for.
    DECISION_ID NUMBER AUTOINCREMENT, PARAM_ID NUMBER, MEASUREMENT_ID NUMBER, DECIDED_FOR_AT TIMESTAMP_NTZ,
    -- Add the colour, the decision, who logged it and when.
    COLOUR VARCHAR, DECISION VARCHAR, LOGGED_BY VARCHAR, LOGGED_AT TIMESTAMP_NTZ);

-- Create the table of control lots if it is missing.
CREATE TABLE IF NOT EXISTS SPC_APP.DEV.CTRL_CONTROL_LOT (
    -- Give it the lot id, the parameter, the control level, the assigned mean and the assigned standard deviation.
    LOT_ID VARCHAR, PARAM_ID NUMBER, LEVEL_ID VARCHAR, ASSIGNED_MEAN FLOAT, ASSIGNED_SD FLOAT,
    -- Add the time range in which the lot applies, its source and the reason.
    VALID_FROM TIMESTAMP_NTZ, VALID_TO TIMESTAMP_NTZ, SOURCE VARCHAR, REASON VARCHAR,
    -- Add who created it and when.
    CREATED_BY VARCHAR, CREATED_AT TIMESTAMP_NTZ);

-- Same settings as the live view: not SECURE, no comment, change tracking off. COPY GRANTS keeps existing grants.
-- Create or replace the view that shows all measurements in one standard shape.
CREATE OR REPLACE VIEW SPC_APP.DEV.V_MEASUREMENT (
    -- Name the columns of the view.
    MEASUREMENT_ID, PARAM_ID, MACHINE_ID, PRODUCT_ID, MEASURED_AT, SUBGROUP_ID, LOT_ID, SEQ_IN_SUBGROUP, VALUE, QUALITY
-- Keep the existing permissions on the view, and start its definition.
) COPY GRANTS AS
-- Select the following columns.
SELECT
    -- Build a measurement id from the machine, tag and time.
    HASH(s.MACHINE_ID, s.TAG, s.TS)  AS MEASUREMENT_ID,
    -- Take the parameter id from the parameter table.
    p.PARAM_ID                       AS PARAM_ID,
    -- Take the machine from the reading.
    s.MACHINE_ID                     AS MACHINE_ID,
    -- Take the product from the reading.
    s.PRODUCT_ID                     AS PRODUCT_ID,
    -- Take the time of the reading as the measurement time.
    s.TS                             AS MEASURED_AT,
    -- Leave the subgroup id empty.
    NULL::VARCHAR                    AS SUBGROUP_ID,
    -- Leave the lot id empty.
    NULL::VARCHAR                    AS LOT_ID,
    -- Leave the position in the subgroup empty.
    NULL::NUMBER                     AS SEQ_IN_SUBGROUP,
    -- Take the measured value.
    s.VALUE                          AS VALUE,
    -- Take the quality code.
    s.QUALITY                        AS QUALITY
-- Read from a combined list of readings.
FROM (
    -- First take the customer's readings, with no product.
    SELECT MACHINE_ID, TAG, TS, VALUE, QUALITY, NULL::VARCHAR AS PRODUCT_ID FROM DEV.READINGS
    -- Add the rows of the next query below them.
    UNION ALL
    -- Take the uploaded readings, with their product.
    SELECT MACHINE_ID, TAG, TS, VALUE, QUALITY, PRODUCT_ID FROM DEV.UPLOADED_READINGS
-- Name the combined list s.
) s
-- Match each reading with its parameter, keeping readings that have none.
LEFT JOIN DEV.DIM_PARAMETER p
       -- Match on both the machine and the tag.
       ON p.MACHINE_ID = s.MACHINE_ID AND p.TAG = s.TAG;

-- Verify (expected: 508 rows, 508 distinct ids, 0 null PARAM_ID, 0 null PRODUCT_ID; per-product counts as before)
-- Count the rows, the different ids, and the rows with no parameter or no product, as a check.
SELECT COUNT(*), COUNT(DISTINCT MEASUREMENT_ID), COUNT_IF(PARAM_ID IS NULL), COUNT_IF(PRODUCT_ID IS NULL) FROM SPC_APP.DEV.V_MEASUREMENT;
-- Count the readings per parameter and product, with the first and last time, as a check.
SELECT PARAM_ID, PRODUCT_ID, COUNT(*), MIN(MEASURED_AT), MAX(MEASURED_AT) FROM SPC_APP.DEV.V_MEASUREMENT GROUP BY 1, 2 ORDER BY 1, 2;
-- Show the view's settings, as a check.
SHOW VIEWS LIKE 'V_MEASUREMENT' IN SCHEMA SPC_APP.DEV;
-- Show the permissions on the view, as a check.
SHOW GRANTS ON VIEW SPC_APP.DEV.V_MEASUREMENT;
