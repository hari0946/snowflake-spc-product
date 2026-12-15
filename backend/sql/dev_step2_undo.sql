-- Undo of DEV step 2. Run only with approval.
-- Use the SPC_ADMIN role for everything below.
USE ROLE SPC_ADMIN;
-- Do not use any secondary roles, so only that role counts.
USE SECONDARY ROLES NONE;
-- Use the SPC_APP database.
USE DATABASE SPC_APP;      -- the view body uses DEV.<name>, exactly as the live view does

-- 1. Restore the view first (definition read from Snowflake on 2026-11-28).
-- Create or replace the view with its old definition.
CREATE OR REPLACE VIEW SPC_APP.DEV.V_MEASUREMENT (
    -- Name the columns of the old view.
    MEASUREMENT_ID, PARAM_ID, MACHINE_ID, PRODUCT_ID, MEASURED_AT, SUBGROUP_ID, SEQ_IN_SUBGROUP, VALUE, QUALITY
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

-- 2. Drop the added columns. Any flag values set after step 2 are lost.
-- Remove the control material column from the parameter table.
ALTER TABLE SPC_APP.DEV.DIM_PARAMETER DROP COLUMN IF EXISTS IS_CONTROL_MATERIAL;
-- Remove the expected drift column from the parameter table.
ALTER TABLE SPC_APP.DEV.DIM_PARAMETER DROP COLUMN IF EXISTS EXPECTED_DRIFT;
-- Remove the customer critical column from the parameter table.
ALTER TABLE SPC_APP.DEV.DIM_PARAMETER DROP COLUMN IF EXISTS IS_CUSTOMER_CRITICAL;

-- 3. The three tables did not exist before step 2. Check they are empty; if any count is above 0, stop and decide first.
-- Count the rows of the corrections table, as a check.
SELECT 'CTRL_MEASUREMENT_CORRECTION', COUNT(*) FROM SPC_APP.DEV.CTRL_MEASUREMENT_CORRECTION
-- Add the count of the pre-control table below it.
UNION ALL SELECT 'CTRL_PRECONTROL_DECISION', COUNT(*) FROM SPC_APP.DEV.CTRL_PRECONTROL_DECISION
-- Add the count of the control lot table below it.
UNION ALL SELECT 'CTRL_CONTROL_LOT', COUNT(*) FROM SPC_APP.DEV.CTRL_CONTROL_LOT;
-- Drop the corrections table.
DROP TABLE IF EXISTS SPC_APP.DEV.CTRL_MEASUREMENT_CORRECTION;
-- Drop the pre-control decision table.
DROP TABLE IF EXISTS SPC_APP.DEV.CTRL_PRECONTROL_DECISION;
-- Drop the control lot table.
DROP TABLE IF EXISTS SPC_APP.DEV.CTRL_CONTROL_LOT;
