-- New account setup for the app: database SPC_APP, schema DEV, role SPC_ADMIN. NOT RUN: waits for approval.
-- Creates new objects only. It does not read, change or drop anything in FACTORY_DB, and loads no data.
-- Table and view definitions come from app/setup_script.sql (same way the old DEV schema was built).

-- 1. A limited role for the app
-- Use the USERADMIN role to create the app's role.
USE ROLE USERADMIN;
-- Create the SPC_ADMIN role if it does not exist yet.
CREATE ROLE IF NOT EXISTS SPC_ADMIN;
-- Give the SPC_ADMIN role to the SYSADMIN role.
GRANT ROLE SPC_ADMIN TO ROLE SYSADMIN;
-- Give the SPC_ADMIN role to the user RAJESH.
GRANT ROLE SPC_ADMIN TO USER RAJESH;

-- 2. Database and schema
-- Use the SYSADMIN role to create the database.
USE ROLE SYSADMIN;
-- Create the SPC_APP database if it does not exist yet.
CREATE DATABASE IF NOT EXISTS SPC_APP;
-- Create the DEV schema inside it if it does not exist yet.
CREATE SCHEMA IF NOT EXISTS SPC_APP.DEV;
-- Allow SPC_ADMIN to use the database.
GRANT USAGE ON DATABASE SPC_APP TO ROLE SPC_ADMIN;
-- Make SPC_ADMIN the owner of the schema.
GRANT OWNERSHIP ON SCHEMA SPC_APP.DEV TO ROLE SPC_ADMIN;

-- Use the SECURITYADMIN role to give out the warehouse right.
USE ROLE SECURITYADMIN;
-- Allow SPC_ADMIN to use the COMPUTE_WH warehouse.
GRANT USAGE ON WAREHOUSE COMPUTE_WH TO ROLE SPC_ADMIN;

-- 3. The app's tables and view, owned by SPC_ADMIN
-- Switch to the SPC_ADMIN role for everything below.
USE ROLE SPC_ADMIN;
-- Do not use any secondary roles, so only that role counts.
USE SECONDARY ROLES NONE;
-- Use the COMPUTE_WH warehouse to run queries.
USE WAREHOUSE COMPUTE_WH;
-- Use the SPC_APP database.
USE DATABASE SPC_APP;
-- Use the DEV schema.
USE SCHEMA DEV;

-- Create the table that lists every measured parameter, if it is missing.
CREATE TABLE IF NOT EXISTS SPC_APP.DEV.DIM_PARAMETER (
    -- A number that the database fills in by itself to identify each parameter.
    PARAM_ID      NUMBER AUTOINCREMENT,
    -- The machine the parameter belongs to.
    MACHINE_ID    VARCHAR,
    -- The tag name of the sensor or measurement.
    TAG           VARCHAR,
    -- The unit of measure.
    UOM           VARCHAR,
    -- The lower specification limit.
    LSL           FLOAT,
    -- The upper specification limit.
    USL           FLOAT,
    -- The target value.
    TARGET        FLOAT,
    -- The smallest step the gauge can show.
    RESOLUTION    FLOAT,
    -- Whether only one side has a specification limit.
    IS_ONE_SIDED  BOOLEAN,
    -- Whether this parameter is a control material.
    IS_CONTROL_MATERIAL  BOOLEAN,
    -- Whether slow drift is expected.
    EXPECTED_DRIFT       BOOLEAN,
    -- Whether this parameter is critical to customers.
    IS_CUSTOMER_CRITICAL BOOLEAN
);

-- Create the table of chart settings if it is missing.
CREATE TABLE IF NOT EXISTS SPC_APP.DEV.CTRL_CHART_CONFIG (
    -- A number that the database fills in by itself to identify each chart.
    CHART_ID          NUMBER AUTOINCREMENT,
    -- The parameter the chart watches.
    PARAM_ID          NUMBER,
    -- The kind of chart.
    CHART_TYPE        VARCHAR,
    -- How readings are grouped into subgroups.
    SUBGROUP_MODE     VARCHAR,
    -- How many readings are in one subgroup.
    SUBGROUP_SIZE     NUMBER,
    -- How many seconds one subgroup covers.
    SUBGROUP_SECONDS  NUMBER,
    -- The set of warning rules the chart uses.
    RULE_SET          VARCHAR,
    -- The start of the baseline period.
    BASELINE_FROM     TIMESTAMP_NTZ,
    -- The end of the baseline period.
    BASELINE_TO       TIMESTAMP_NTZ,
    -- The lambda setting of an EWMA chart.
    LAMBDA            FLOAT,
    -- The L setting of an EWMA chart.
    EWMA_L            FLOAT,
    -- The k setting of a CUSUM chart.
    CUSUM_K           FLOAT,
    -- The h setting of a CUSUM chart.
    CUSUM_H           FLOAT,
    -- Whether the chart is switched on.
    IS_ACTIVE         BOOLEAN,
    -- Whether the chart is critical.
    IS_CRITICAL       BOOLEAN,
    -- The machine the chart belongs to.
    MACHINE_ID        VARCHAR,
    -- The product the chart belongs to.
    PRODUCT_ID        VARCHAR
);

-- Create the table of control limits if it is missing.
CREATE TABLE IF NOT EXISTS SPC_APP.DEV.CTRL_LIMITS (
    -- A number that the database fills in by itself to identify each set of limits.
    LIMIT_ID          NUMBER AUTOINCREMENT,
    -- The chart these limits belong to.
    CHART_ID          NUMBER,
    -- The centre line.
    CL                FLOAT,
    -- The upper control limit.
    UCL               FLOAT,
    -- The lower control limit.
    LCL               FLOAT,
    -- The spread the limits are based on.
    SIGMA             FLOAT,
    -- The method used to work out the spread.
    SIGMA_METHOD      VARCHAR,
    -- How many points were used.
    N_POINTS          NUMBER,
    -- Where the limits came from.
    LIMIT_SOURCE      VARCHAR,
    -- The time from which the limits apply.
    VALID_FROM        TIMESTAMP_NTZ,
    -- The time until which the limits apply.
    VALID_TO          TIMESTAMP_NTZ,
    -- The person who locked the limits.
    LOCKED_BY         VARCHAR,
    -- The time they were locked.
    LOCKED_AT         TIMESTAMP_NTZ,
    -- The version of the constants used.
    CONSTANTS_VERSION VARCHAR,
    -- The id of the query that supplied the data.
    SOURCE_QUERY_ID   VARCHAR,
    -- The start of the baseline period used.
    BASELINE_FROM     TIMESTAMP_NTZ,
    -- The end of the baseline period used.
    BASELINE_TO       TIMESTAMP_NTZ
);

-- Create the table of signals if it is missing.
CREATE TABLE IF NOT EXISTS SPC_APP.DEV.CTRL_SIGNAL (
    -- A number that the database fills in by itself to identify each signal.
    SIGNAL_ID          NUMBER AUTOINCREMENT,
    -- The chart that raised the signal.
    CHART_ID           NUMBER,
    -- The point that caused it.
    POINT_ID           NUMBER,
    -- The code of the rule that was broken.
    RULE_CODE          VARCHAR,
    -- Whether it was on the upper or lower side.
    SIDE               VARCHAR,
    -- How serious it is.
    SEVERITY           VARCHAR,
    -- The list of points that formed the pattern.
    PATTERN_POINT_IDS  ARRAY,
    -- The limits that were in use.
    LIMIT_ID           NUMBER,
    -- The time the signal was found.
    DETECTED_AT        TIMESTAMP_NTZ,
    -- The person who acknowledged it.
    ACKNOWLEDGED_BY    VARCHAR,
    -- The time it was acknowledged.
    ACKNOWLEDGED_AT    TIMESTAMP_NTZ,
    -- A note written when it was acknowledged.
    ACKNOWLEDGE_NOTE   VARCHAR,
    -- The status of the signal.
    STATUS             VARCHAR,
    -- The code of the cause.
    CAUSE_CODE         VARCHAR,
    -- The text of the action taken.
    ACTION_TEXT        VARCHAR,
    -- A note that the action worked.
    VERIFICATION       VARCHAR,
    -- The person who closed it.
    CLOSED_BY          VARCHAR,
    -- The time it was closed.
    CLOSED_AT          TIMESTAMP_NTZ
);

-- Create the table of rules per chart if it is missing.
CREATE TABLE IF NOT EXISTS SPC_APP.DEV.CTRL_CHART_RULE (
    -- The chart the rule belongs to.
    CHART_ID   NUMBER,
    -- The code of the rule.
    RULE_CODE  VARCHAR,
    -- Whether the rule is switched on.
    ENABLED    BOOLEAN,
    -- The settings of the rule.
    PARAMS     VARIANT
);

-- Create the table of excluded readings if it is missing.
CREATE TABLE IF NOT EXISTS SPC_APP.DEV.CTRL_EXCLUSION (
    -- The reading that was left out.
    MEASUREMENT_ID  NUMBER,
    -- The reason.
    REASON          VARCHAR,
    -- The person who left it out.
    EXCLUDED_BY     VARCHAR,
    -- The time it was left out.
    EXCLUDED_AT     TIMESTAMP_NTZ,
    -- A short code for the reason.
    CODE            VARCHAR,
    -- The event that explains it.
    EVENT_ID        NUMBER
);

-- Create the table of events if it is missing.
CREATE TABLE IF NOT EXISTS SPC_APP.DEV.FACT_EVENT (
    -- A number that the database fills in by itself to identify each event.
    EVENT_ID    NUMBER AUTOINCREMENT,
    -- The machine the event happened on.
    MACHINE_ID  VARCHAR,
    -- The kind of event.
    EVENT_TYPE  VARCHAR,
    -- The time the event started.
    STARTED_AT  TIMESTAMP_NTZ,
    -- The time the event ended.
    ENDED_AT    TIMESTAMP_NTZ,
    -- A free-text note.
    NOTE        VARCHAR
);

-- Create the table of defect classes if it is missing.
CREATE TABLE IF NOT EXISTS SPC_APP.DEV.DIM_DEFECT_CLASS (
    -- A number that the database fills in by itself to identify each class.
    DEFECT_CLASS_ID  NUMBER AUTOINCREMENT,
    -- The parameter the class belongs to.
    PARAM_ID         NUMBER,
    -- The name of the class.
    NAME             VARCHAR,
    -- The weight of the class.
    WEIGHT           FLOAT
);

-- Create the table of defect counts per inspection if it is missing.
CREATE TABLE IF NOT EXISTS SPC_APP.DEV.INSPECTION_DEFECT_COUNT (
    -- The inspection the count belongs to.
    INSPECTION_ID    NUMBER,
    -- The defect class that was counted.
    DEFECT_CLASS_ID  NUMBER,
    -- How many defects of that class were found.
    DEFECT_COUNT     NUMBER
);

-- Create the table of measurement system studies if it is missing.
CREATE TABLE IF NOT EXISTS SPC_APP.DEV.MSA_STUDY (
    -- A number that the database fills in by itself to identify each study.
    STUDY_ID      NUMBER AUTOINCREMENT,
    -- The parameter that was studied.
    PARAM_ID      NUMBER,
    -- The type of study.
    STUDY_TYPE    VARCHAR,
    -- The date of the study.
    STUDY_DATE    DATE,
    -- How many parts were measured.
    N_PARTS       NUMBER,
    -- How many operators took part.
    N_OPERATORS   NUMBER,
    -- How many times each part was measured.
    N_TRIALS      NUMBER
);

-- Create the table of study readings if it is missing.
CREATE TABLE IF NOT EXISTS SPC_APP.DEV.FACT_MSA_READING (
    -- The study the reading belongs to.
    STUDY_ID         NUMBER,
    -- The number of the part.
    PART_NO          NUMBER,
    -- The operator who took the reading.
    OPERATOR_ID      VARCHAR,
    -- The number of the trial.
    TRIAL_NO         NUMBER,
    -- The measured value.
    VALUE            FLOAT,
    -- A rating given to the part.
    RATING           FLOAT,
    -- The true reference value of the part.
    REFERENCE_VALUE  FLOAT
);

-- Create the audit log table if it is missing.
CREATE TABLE IF NOT EXISTS SPC_APP.DEV.AUDIT_LOG (
    -- A number that the database fills in by itself to identify each row.
    AUDIT_ID     NUMBER AUTOINCREMENT,
    -- The time the event happened.
    EVENT_AT     TIMESTAMP_NTZ,
    -- The person who did it.
    ACTOR        VARCHAR,
    -- The role that person had.
    ACTOR_ROLE   VARCHAR,
    -- What they did.
    ACTION       VARCHAR,
    -- The kind of item that was changed.
    ENTITY_TYPE  VARCHAR,
    -- The id of the item that was changed.
    ENTITY_ID    VARCHAR,
    -- The facts about the request.
    DETAILS      VARIANT,
    -- The id of the database query.
    QUERY_ID     VARCHAR
);

-- Create the table of measurement corrections if it is missing.
CREATE TABLE IF NOT EXISTS SPC_APP.DEV.CTRL_MEASUREMENT_CORRECTION (
    -- A number that the database fills in by itself to identify each correction.
    CORRECTION_ID   NUMBER AUTOINCREMENT,
    -- The measurement that was corrected.
    MEASUREMENT_ID  NUMBER,
    -- The value before the correction.
    ORIGINAL_VALUE  FLOAT,
    -- The value after the correction.
    NEW_VALUE       FLOAT,
    -- The reason for the correction.
    REASON          VARCHAR,
    -- The person who made the correction.
    CORRECTED_BY    VARCHAR,
    -- The time of the correction.
    CORRECTED_AT    TIMESTAMP_NTZ
);

-- Create the table of pre-control decisions if it is missing.
CREATE TABLE IF NOT EXISTS SPC_APP.DEV.CTRL_PRECONTROL_DECISION (
    -- A number that the database fills in by itself to identify each decision.
    DECISION_ID     NUMBER AUTOINCREMENT,
    -- The parameter the decision is about.
    PARAM_ID        NUMBER,
    -- The measurement the decision is about.
    MEASUREMENT_ID  NUMBER,
    -- The time the decision applies to.
    DECIDED_FOR_AT  TIMESTAMP_NTZ,
    -- The colour zone.
    COLOUR          VARCHAR,
    -- The decision that was taken.
    DECISION        VARCHAR,
    -- The person who recorded it.
    LOGGED_BY       VARCHAR,
    -- The time it was recorded.
    LOGGED_AT       TIMESTAMP_NTZ
);

-- Create the table of control lots if it is missing.
CREATE TABLE IF NOT EXISTS SPC_APP.DEV.CTRL_CONTROL_LOT (
    -- The id of the lot.
    LOT_ID         VARCHAR,
    -- The parameter the lot is used for.
    PARAM_ID       NUMBER,
    -- The control level of the lot.
    LEVEL_ID       VARCHAR,
    -- The assigned average value.
    ASSIGNED_MEAN  FLOAT,
    -- The assigned standard deviation.
    ASSIGNED_SD    FLOAT,
    -- The time from which the lot is used.
    VALID_FROM     TIMESTAMP_NTZ,
    -- The time until which the lot is used.
    VALID_TO       TIMESTAMP_NTZ,
    -- Where the assigned values came from.
    SOURCE         VARCHAR,
    -- The reason the lot was added.
    REASON         VARCHAR,
    -- The person who added it.
    CREATED_BY     VARCHAR,
    -- The time it was added.
    CREATED_AT     TIMESTAMP_NTZ
);

-- Create the table of chart notices if it is missing.
CREATE TABLE IF NOT EXISTS SPC_APP.DEV.CTRL_CHART_NOTICE (
    -- A number that the database fills in by itself to identify each notice.
    NOTICE_ID   NUMBER AUTOINCREMENT,
    -- The chart the notice belongs to.
    CHART_ID    NUMBER,
    -- The limits the notice is about.
    LIMIT_ID    NUMBER,
    -- The kind of notice.
    KIND        VARCHAR,
    -- The details of the notice.
    DETAILS     VARIANT,
    -- The time the notice was created.
    CREATED_AT  TIMESTAMP_NTZ,
    -- The person or process that created it.
    CREATED_BY  VARCHAR
);

-- Create the table of reaction plans if it is missing.
CREATE TABLE IF NOT EXISTS SPC_APP.DEV.CTRL_REACTION_PLAN (
    -- The chart the plan belongs to.
    CHART_ID   NUMBER,
    -- The severity the step is for.
    SEVERITY   VARCHAR,
    -- The order of the step.
    STEP_NO    NUMBER,
    -- The text of the step.
    STEP_TEXT  VARCHAR
);

-- Create the table of requests to change limits if it is missing.
CREATE TABLE IF NOT EXISTS SPC_APP.DEV.CTRL_LIMIT_REVISION (
    -- A number that the database fills in by itself to identify each request.
    REVISION_ID      NUMBER AUTOINCREMENT,
    -- The chart the request is about.
    CHART_ID         NUMBER,
    -- The person who asked.
    REQUESTED_BY     VARCHAR,
    -- The time of the request.
    REQUESTED_AT     TIMESTAMP_NTZ,
    -- The status of the request.
    STATUS           VARCHAR,
    -- The event that caused the change.
    CHANGE_EVENT_ID  NUMBER,
    -- The reason why the limits should change.
    JUSTIFICATION    VARCHAR,
    -- The start of the new baseline.
    BASELINE_FROM    TIMESTAMP_NTZ,
    -- The end of the new baseline.
    BASELINE_TO      TIMESTAMP_NTZ,
    -- The person who approved it.
    APPROVED_BY      VARCHAR,
    -- The time it was approved.
    APPROVED_AT      TIMESTAMP_NTZ,
    -- The new limits that came out of it.
    LIMIT_ID         NUMBER
);

-- Create the table of app settings if it is missing.
CREATE TABLE IF NOT EXISTS SPC_APP.DEV.APP_CONFIG (
    -- The name of the setting.
    KEY    VARCHAR,
    -- The value of the setting.
    VALUE  VARIANT
);

-- Create the table of uploaded readings if it is missing.
CREATE TABLE IF NOT EXISTS SPC_APP.DEV.UPLOADED_READINGS (
    -- The machine the reading is from.
    MACHINE_ID  VARCHAR,
    -- The tag the reading is from.
    TAG         VARCHAR,
    -- The time of the reading.
    TS          TIMESTAMP_NTZ,
    -- The measured value, with up to 6 decimal places.
    VALUE       NUMBER(18,6),
    -- The quality code.
    QUALITY     NUMBER,
    -- The product that was running.
    PRODUCT_ID  VARCHAR
);

-- Add the control material column to the parameter table if it is missing.
ALTER TABLE SPC_APP.DEV.DIM_PARAMETER ADD COLUMN IF NOT EXISTS IS_CONTROL_MATERIAL BOOLEAN;

-- Add the expected drift column to the parameter table if it is missing.
ALTER TABLE SPC_APP.DEV.DIM_PARAMETER ADD COLUMN IF NOT EXISTS EXPECTED_DRIFT BOOLEAN;

-- Add the customer critical column to the parameter table if it is missing.
ALTER TABLE SPC_APP.DEV.DIM_PARAMETER ADD COLUMN IF NOT EXISTS IS_CUSTOMER_CRITICAL BOOLEAN;

-- Add the baseline start column to the limits table if it is missing.
ALTER TABLE SPC_APP.DEV.CTRL_LIMITS ADD COLUMN IF NOT EXISTS BASELINE_FROM TIMESTAMP_NTZ;

-- Add the baseline end column to the limits table if it is missing.
ALTER TABLE SPC_APP.DEV.CTRL_LIMITS ADD COLUMN IF NOT EXISTS BASELINE_TO TIMESTAMP_NTZ;

-- Add the acknowledged-by column to the signal table if it is missing.
ALTER TABLE SPC_APP.DEV.CTRL_SIGNAL ADD COLUMN IF NOT EXISTS ACKNOWLEDGED_BY VARCHAR;

-- Add the acknowledged-at column to the signal table if it is missing.
ALTER TABLE SPC_APP.DEV.CTRL_SIGNAL ADD COLUMN IF NOT EXISTS ACKNOWLEDGED_AT TIMESTAMP_NTZ;

-- Add the acknowledge note column to the signal table if it is missing.
ALTER TABLE SPC_APP.DEV.CTRL_SIGNAL ADD COLUMN IF NOT EXISTS ACKNOWLEDGE_NOTE VARCHAR;

-- Add the status column to the signal table if it is missing.
ALTER TABLE SPC_APP.DEV.CTRL_SIGNAL ADD COLUMN IF NOT EXISTS STATUS VARCHAR;

-- Add the cause code column to the signal table if it is missing.
ALTER TABLE SPC_APP.DEV.CTRL_SIGNAL ADD COLUMN IF NOT EXISTS CAUSE_CODE VARCHAR;

-- Add the action text column to the signal table if it is missing.
ALTER TABLE SPC_APP.DEV.CTRL_SIGNAL ADD COLUMN IF NOT EXISTS ACTION_TEXT VARCHAR;

-- Add the verification column to the signal table if it is missing.
ALTER TABLE SPC_APP.DEV.CTRL_SIGNAL ADD COLUMN IF NOT EXISTS VERIFICATION VARCHAR;

-- Add the closed-by column to the signal table if it is missing.
ALTER TABLE SPC_APP.DEV.CTRL_SIGNAL ADD COLUMN IF NOT EXISTS CLOSED_BY VARCHAR;

-- Add the closed-at column to the signal table if it is missing.
ALTER TABLE SPC_APP.DEV.CTRL_SIGNAL ADD COLUMN IF NOT EXISTS CLOSED_AT TIMESTAMP_NTZ;

-- Add the reason code column to the exclusion table if it is missing.
ALTER TABLE SPC_APP.DEV.CTRL_EXCLUSION ADD COLUMN IF NOT EXISTS CODE VARCHAR;

-- Add the event id column to the exclusion table if it is missing.
ALTER TABLE SPC_APP.DEV.CTRL_EXCLUSION ADD COLUMN IF NOT EXISTS EVENT_ID NUMBER;

-- Add the active column to the chart settings table if it is missing.
ALTER TABLE SPC_APP.DEV.CTRL_CHART_CONFIG ADD COLUMN IF NOT EXISTS IS_ACTIVE BOOLEAN;

-- Add the critical column to the chart settings table if it is missing.
ALTER TABLE SPC_APP.DEV.CTRL_CHART_CONFIG ADD COLUMN IF NOT EXISTS IS_CRITICAL BOOLEAN;

-- Add the machine column to the chart settings table if it is missing.
ALTER TABLE SPC_APP.DEV.CTRL_CHART_CONFIG ADD COLUMN IF NOT EXISTS MACHINE_ID VARCHAR;

-- Add the product column to the chart settings table if it is missing.
ALTER TABLE SPC_APP.DEV.CTRL_CHART_CONFIG ADD COLUMN IF NOT EXISTS PRODUCT_ID VARCHAR;

-- Create the table of the customer's readings if it is missing.
CREATE TABLE IF NOT EXISTS SPC_APP.DEV.READINGS (MACHINE_ID VARCHAR, TAG VARCHAR, TS TIMESTAMP_NTZ, VALUE NUMBER(18,6), QUALITY NUMBER);

-- Create or replace the view that shows all measurements in one standard shape.
CREATE OR REPLACE VIEW SPC_APP.DEV.V_MEASUREMENT AS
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
                    SELECT MACHINE_ID, TAG, TS, VALUE, QUALITY, NULL::VARCHAR AS PRODUCT_ID FROM SPC_APP.DEV.READINGS
                    -- Add the rows of the next query below them.
                    UNION ALL
                    -- Take the uploaded readings, with their product.
                    SELECT MACHINE_ID, TAG, TS, VALUE, QUALITY, PRODUCT_ID FROM SPC_APP.DEV.UPLOADED_READINGS
                -- Name the combined list s.
                ) s
                -- Match each reading with its parameter, keeping readings that have none.
                LEFT JOIN SPC_APP.DEV.DIM_PARAMETER p
                       -- Match on both the machine and the tag.
                       ON p.MACHINE_ID = s.MACHINE_ID AND p.TAG = s.TAG;

-- Empty for now; the Charts page reads V_INSPECTION.
-- Create the table of inspections if it is missing.
CREATE TABLE IF NOT EXISTS SPC_APP.DEV.INSPECTIONS (MACHINE_ID VARCHAR, TAG VARCHAR, TS TIMESTAMP_NTZ, SAMPLE_SIZE NUMBER, DEFECTIVES NUMBER, DEFECTS NUMBER, OPPORTUNITIES NUMBER);

-- Create or replace the view that shows all inspections in one standard shape.
CREATE OR REPLACE VIEW SPC_APP.DEV.V_INSPECTION AS
                -- Select the following columns.
                SELECT
                    -- Build an inspection id from the machine, tag and time.
                    HASH(i.MACHINE_ID, i.TAG, i.TS)  AS INSPECTION_ID,
                    -- Take the parameter id from the parameter table.
                    p.PARAM_ID                       AS PARAM_ID,
                    -- Take the time of the inspection.
                    i.TS                             AS INSPECTED_AT,
                    -- Take the sample size.
                    i.SAMPLE_SIZE                    AS SAMPLE_SIZE,
                    -- Take the number of defectives.
                    i.DEFECTIVES                     AS DEFECTIVES,
                    -- Take the number of defects.
                    i.DEFECTS                        AS DEFECTS,
                    -- Take the number of opportunities.
                    i.OPPORTUNITIES                  AS OPPORTUNITIES,
                    -- Leave the units empty.
                    NULL::VARCHAR                    AS UNITS
                -- Read from the inspections table.
                FROM SPC_APP.DEV.INSPECTIONS i
                -- Match each inspection with its parameter, keeping inspections that have none.
                LEFT JOIN SPC_APP.DEV.DIM_PARAMETER p
                       -- Match on both the machine and the tag.
                       ON p.MACHINE_ID = i.MACHINE_ID AND p.TAG = i.TAG;
