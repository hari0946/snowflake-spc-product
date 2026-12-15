-- Native App setup script. Objects only; no other logic.
--
-- NOT INCLUDED YET (details not supplied; waiting for the product owner):
--   * APP_CONFIG seed rows GOOD_QUALITY_CODES, MAX_ROWS, WAREHOUSE (values not specified)
--   * the application role name is a PLACEHOLDER (app_public); GOOD_QUALITY_CODES is missing from the
--     service environment (see services/spc_service.yaml)

-- Create the CORE schema (a folder for the app's tables) if it does not exist yet.
CREATE SCHEMA IF NOT EXISTS CORE;

-- ---------------------------------------------------------------- app-owned tables

-- Create the table that lists every measured parameter (one tag on one machine), if it is missing.
CREATE TABLE IF NOT EXISTS CORE.DIM_PARAMETER (
    -- A number that the database fills in by itself to identify each parameter.
    PARAM_ID      NUMBER AUTOINCREMENT,
    -- The machine the parameter belongs to.
    MACHINE_ID    VARCHAR,
    -- The tag name of the sensor or measurement.
    TAG           VARCHAR,
    -- The unit of measure, such as mm or percent.
    UOM           VARCHAR,
    -- The lower specification limit: the lowest value that is still acceptable.
    LSL           FLOAT,
    -- The upper specification limit: the highest value that is still acceptable.
    USL           FLOAT,
    -- The target value that the process should aim for.
    TARGET        FLOAT,
    -- The smallest step the gauge can show.
    RESOLUTION    FLOAT,
    -- Whether only one side has a specification limit (true or false).
    IS_ONE_SIDED  BOOLEAN,
    -- Whether this parameter is a control material used to check the gauge.
    IS_CONTROL_MATERIAL  BOOLEAN,
    -- Whether slow drift is expected for this parameter.
    EXPECTED_DRIFT       BOOLEAN,
    -- Whether this parameter is critical to customers.
    IS_CUSTOMER_CRITICAL BOOLEAN
);

-- Create the table that stores the settings of each control chart, if it is missing.
CREATE TABLE IF NOT EXISTS CORE.CTRL_CHART_CONFIG (
    -- A number that the database fills in by itself to identify each chart.
    CHART_ID          NUMBER AUTOINCREMENT,
    -- The parameter this chart watches.
    PARAM_ID          NUMBER,
    -- The kind of chart, such as individuals or EWMA.
    CHART_TYPE        VARCHAR,
    -- How readings are grouped into subgroups.
    SUBGROUP_MODE     VARCHAR,
    -- How many readings are in one subgroup.
    SUBGROUP_SIZE     NUMBER,
    -- How many seconds one subgroup covers.
    SUBGROUP_SECONDS  NUMBER,
    -- The set of warning rules the chart uses.
    RULE_SET          VARCHAR,
    -- The start of the baseline period used to work out limits.
    BASELINE_FROM     TIMESTAMP_NTZ,
    -- The end of the baseline period.
    BASELINE_TO       TIMESTAMP_NTZ,
    -- The lambda setting of an EWMA chart (how fast it forgets old readings).
    LAMBDA            FLOAT,
    -- The L setting of an EWMA chart (the width of its limits).
    EWMA_L            FLOAT,
    -- The k setting of a CUSUM chart (the size of shift to ignore).
    CUSUM_K           FLOAT,
    -- The h setting of a CUSUM chart (the level that raises a warning).
    CUSUM_H           FLOAT,
    -- Whether the chart is switched on and being watched.
    IS_ACTIVE         BOOLEAN,
    -- Whether the chart is critical.
    IS_CRITICAL       BOOLEAN,
    -- The machine the chart belongs to.
    MACHINE_ID        VARCHAR,
    -- The product the chart belongs to.
    PRODUCT_ID        VARCHAR
);

-- Create the table that stores the control limits of each chart, if it is missing.
CREATE TABLE IF NOT EXISTS CORE.CTRL_LIMITS (
    -- A number that the database fills in by itself to identify each set of limits.
    LIMIT_ID          NUMBER AUTOINCREMENT,
    -- The chart these limits belong to.
    CHART_ID          NUMBER,
    -- The centre line (the average).
    CL                FLOAT,
    -- The upper control limit.
    UCL               FLOAT,
    -- The lower control limit.
    LCL               FLOAT,
    -- The spread of the process that the limits are based on.
    SIGMA             FLOAT,
    -- The method used to work out the spread.
    SIGMA_METHOD      VARCHAR,
    -- How many points were used to work out the limits.
    N_POINTS          NUMBER,
    -- Where the limits came from.
    LIMIT_SOURCE      VARCHAR,
    -- The time from which the limits apply.
    VALID_FROM        TIMESTAMP_NTZ,
    -- The time until which the limits apply.
    VALID_TO          TIMESTAMP_NTZ,
    -- The person who locked (froze) the limits.
    LOCKED_BY         VARCHAR,
    -- The time the limits were locked.
    LOCKED_AT         TIMESTAMP_NTZ,
    -- The version of the constants used in the calculation.
    CONSTANTS_VERSION VARCHAR,
    -- The id of the database query that supplied the data.
    SOURCE_QUERY_ID   VARCHAR,
    -- The start of the baseline period used.
    BASELINE_FROM     TIMESTAMP_NTZ,
    -- The end of the baseline period used.
    BASELINE_TO       TIMESTAMP_NTZ
);

-- Create the table that stores the warnings (signals) that the charts raise, if it is missing.
CREATE TABLE IF NOT EXISTS CORE.CTRL_SIGNAL (
    -- A number that the database fills in by itself to identify each signal.
    SIGNAL_ID          NUMBER AUTOINCREMENT,
    -- The chart that raised the signal.
    CHART_ID           NUMBER,
    -- The point on the chart that caused it.
    POINT_ID           NUMBER,
    -- The code of the rule that was broken.
    RULE_CODE          VARCHAR,
    -- Whether the point was on the upper or lower side.
    SIDE               VARCHAR,
    -- How serious the signal is.
    SEVERITY           VARCHAR,
    -- The list of points that formed the pattern.
    PATTERN_POINT_IDS  ARRAY,
    -- The limits that were in use.
    LIMIT_ID           NUMBER,
    -- The time the signal was found.
    DETECTED_AT        TIMESTAMP_NTZ,
    -- The person who acknowledged the signal.
    ACKNOWLEDGED_BY    VARCHAR,
    -- The time it was acknowledged.
    ACKNOWLEDGED_AT    TIMESTAMP_NTZ,
    -- A note written when it was acknowledged.
    ACKNOWLEDGE_NOTE   VARCHAR,
    -- The current status of the signal, such as open or closed.
    STATUS             VARCHAR,
    -- The code of the cause that was found.
    CAUSE_CODE         VARCHAR,
    -- The text of the action that was taken.
    ACTION_TEXT        VARCHAR,
    -- A note that the action worked.
    VERIFICATION       VARCHAR,
    -- The person who closed the signal.
    CLOSED_BY          VARCHAR,
    -- The time it was closed.
    CLOSED_AT          TIMESTAMP_NTZ
);

-- Create the table that stores which rules are switched on for each chart, if it is missing.
CREATE TABLE IF NOT EXISTS CORE.CTRL_CHART_RULE (
    -- The chart the rule belongs to.
    CHART_ID   NUMBER,
    -- The code of the rule.
    RULE_CODE  VARCHAR,
    -- Whether the rule is switched on.
    ENABLED    BOOLEAN,
    -- The settings of the rule, stored as flexible data.
    PARAMS     VARIANT
);

-- Create the table that stores readings that were left out of the charts, if it is missing.
CREATE TABLE IF NOT EXISTS CORE.CTRL_EXCLUSION (
    -- The reading that was left out.
    MEASUREMENT_ID  NUMBER,
    -- The reason it was left out.
    REASON          VARCHAR,
    -- The person who left it out.
    EXCLUDED_BY     VARCHAR,
    -- The time it was left out.
    EXCLUDED_AT     TIMESTAMP_NTZ,
    -- A short code for the reason.
    CODE            VARCHAR,
    -- The event that explains it, if there is one.
    EVENT_ID        NUMBER
);

-- Create the table that stores events such as stops and changes, if it is missing.
CREATE TABLE IF NOT EXISTS CORE.FACT_EVENT (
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
    -- A free-text note about the event.
    NOTE        VARCHAR
);

-- Create the table that stores the defect classes and their weights, if it is missing.
CREATE TABLE IF NOT EXISTS CORE.DIM_DEFECT_CLASS (
    -- A number that the database fills in by itself to identify each class.
    DEFECT_CLASS_ID  NUMBER AUTOINCREMENT,
    -- The parameter the class belongs to.
    PARAM_ID         NUMBER,
    -- The name of the class, such as minor or critical.
    NAME             VARCHAR,
    -- The weight of the class in the demerit score.
    WEIGHT           FLOAT
);

-- Create the table that stores how many defects of each class were found in each inspection, if it is missing.
CREATE TABLE IF NOT EXISTS CORE.INSPECTION_DEFECT_COUNT (
    -- The inspection the count belongs to.
    INSPECTION_ID    NUMBER,
    -- The defect class that was counted.
    DEFECT_CLASS_ID  NUMBER,
    -- How many defects of that class were found.
    DEFECT_COUNT     NUMBER
);

-- Create the table that stores measurement system studies, if it is missing.
CREATE TABLE IF NOT EXISTS CORE.MSA_STUDY (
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

-- Create the table that stores the readings of the measurement system studies, if it is missing.
CREATE TABLE IF NOT EXISTS CORE.FACT_MSA_READING (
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
    -- A rating given to the part, for studies that use ratings.
    RATING           FLOAT,
    -- The true reference value of the part.
    REFERENCE_VALUE  FLOAT
);

-- Every write route appends one row. DETAILS holds the request-specific facts (ids, values, reasons).
-- Create the audit log table: one row is added for every change a user makes.
CREATE TABLE IF NOT EXISTS CORE.AUDIT_LOG (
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
    -- The facts about the request, stored as flexible data.
    DETAILS      VARIANT,
    -- The id of the database query.
    QUERY_ID     VARCHAR
);

-- Ordered reaction steps per chart and signal severity; a chart cannot be activated without a plan.
-- Create the table that stores corrections made to measurements, if it is missing.
CREATE TABLE IF NOT EXISTS CORE.CTRL_MEASUREMENT_CORRECTION (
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

-- Pre-control decisions (go / adjust / stop): their own log, never CTRL_SIGNAL (pre-control is not a statistical control chart).
-- Create the table that stores pre-control decisions (go, adjust or stop), if it is missing.
CREATE TABLE IF NOT EXISTS CORE.CTRL_PRECONTROL_DECISION (
    -- A number that the database fills in by itself to identify each decision.
    DECISION_ID     NUMBER AUTOINCREMENT,
    -- The parameter the decision is about.
    PARAM_ID        NUMBER,
    -- The measurement the decision is about.
    MEASUREMENT_ID  NUMBER,
    -- The time the decision applies to.
    DECIDED_FOR_AT  TIMESTAMP_NTZ,
    -- The colour zone of the measurement.
    COLOUR          VARCHAR,
    -- The decision that was taken.
    DECISION        VARCHAR,
    -- The person who recorded it.
    LOGGED_BY       VARCHAR,
    -- The time it was recorded.
    LOGGED_AT       TIMESTAMP_NTZ
);

-- Create the table that stores control lots (material with known values), if it is missing.
CREATE TABLE IF NOT EXISTS CORE.CTRL_CONTROL_LOT (
    -- The id of the lot.
    LOT_ID         VARCHAR,
    -- The parameter the lot is used for.
    PARAM_ID       NUMBER,
    -- The control level of the lot.
    LEVEL_ID       VARCHAR,
    -- The assigned average value of the lot.
    ASSIGNED_MEAN  FLOAT,
    -- The assigned standard deviation of the lot.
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

-- Create the table that stores notices shown on a chart, if it is missing.
CREATE TABLE IF NOT EXISTS CORE.CTRL_CHART_NOTICE (
    -- A number that the database fills in by itself to identify each notice.
    NOTICE_ID   NUMBER AUTOINCREMENT,
    -- The chart the notice belongs to.
    CHART_ID    NUMBER,
    -- The limits the notice is about.
    LIMIT_ID    NUMBER,
    -- The kind of notice.
    KIND        VARCHAR,
    -- The details of the notice, stored as flexible data.
    DETAILS     VARIANT,
    -- The time the notice was created.
    CREATED_AT  TIMESTAMP_NTZ,
    -- The person or process that created it.
    CREATED_BY  VARCHAR
);

-- Create the table that stores the reaction plan of each chart, if it is missing.
CREATE TABLE IF NOT EXISTS CORE.CTRL_REACTION_PLAN (
    -- The chart the plan belongs to.
    CHART_ID   NUMBER,
    -- The severity of the signal the step is for.
    SEVERITY   VARCHAR,
    -- The order of the step.
    STEP_NO    NUMBER,
    -- The text of the step.
    STEP_TEXT  VARCHAR
);

-- Requests to revise frozen limits after a real process change (pending approval on critical charts).
-- Create the table that stores requests to change frozen limits, if it is missing.
CREATE TABLE IF NOT EXISTS CORE.CTRL_LIMIT_REVISION (
    -- A number that the database fills in by itself to identify each request.
    REVISION_ID      NUMBER AUTOINCREMENT,
    -- The chart the request is about.
    CHART_ID         NUMBER,
    -- The person who asked.
    REQUESTED_BY     VARCHAR,
    -- The time of the request.
    REQUESTED_AT     TIMESTAMP_NTZ,
    -- The status of the request, such as pending or approved.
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

-- Columns added after the first release (idempotent: a no-op on a fresh install).
-- Add the control material column to the parameter table if it is not there yet.
ALTER TABLE CORE.DIM_PARAMETER ADD COLUMN IF NOT EXISTS IS_CONTROL_MATERIAL BOOLEAN;
-- Add the expected drift column to the parameter table if it is not there yet.
ALTER TABLE CORE.DIM_PARAMETER ADD COLUMN IF NOT EXISTS EXPECTED_DRIFT BOOLEAN;
-- Add the customer critical column to the parameter table if it is not there yet.
ALTER TABLE CORE.DIM_PARAMETER ADD COLUMN IF NOT EXISTS IS_CUSTOMER_CRITICAL BOOLEAN;
-- Add the baseline start column to the limits table if it is not there yet.
ALTER TABLE CORE.CTRL_LIMITS ADD COLUMN IF NOT EXISTS BASELINE_FROM TIMESTAMP_NTZ;
-- Add the baseline end column to the limits table if it is not there yet.
ALTER TABLE CORE.CTRL_LIMITS ADD COLUMN IF NOT EXISTS BASELINE_TO TIMESTAMP_NTZ;
-- Add the acknowledged-by column to the signal table if it is not there yet.
ALTER TABLE CORE.CTRL_SIGNAL ADD COLUMN IF NOT EXISTS ACKNOWLEDGED_BY VARCHAR;
-- Add the acknowledged-at column to the signal table if it is not there yet.
ALTER TABLE CORE.CTRL_SIGNAL ADD COLUMN IF NOT EXISTS ACKNOWLEDGED_AT TIMESTAMP_NTZ;
-- Add the acknowledge note column to the signal table if it is not there yet.
ALTER TABLE CORE.CTRL_SIGNAL ADD COLUMN IF NOT EXISTS ACKNOWLEDGE_NOTE VARCHAR;
-- Add the status column to the signal table if it is not there yet.
ALTER TABLE CORE.CTRL_SIGNAL ADD COLUMN IF NOT EXISTS STATUS VARCHAR;
-- Add the cause code column to the signal table if it is not there yet.
ALTER TABLE CORE.CTRL_SIGNAL ADD COLUMN IF NOT EXISTS CAUSE_CODE VARCHAR;
-- Add the action text column to the signal table if it is not there yet.
ALTER TABLE CORE.CTRL_SIGNAL ADD COLUMN IF NOT EXISTS ACTION_TEXT VARCHAR;
-- Add the verification column to the signal table if it is not there yet.
ALTER TABLE CORE.CTRL_SIGNAL ADD COLUMN IF NOT EXISTS VERIFICATION VARCHAR;
-- Add the closed-by column to the signal table if it is not there yet.
ALTER TABLE CORE.CTRL_SIGNAL ADD COLUMN IF NOT EXISTS CLOSED_BY VARCHAR;
-- Add the closed-at column to the signal table if it is not there yet.
ALTER TABLE CORE.CTRL_SIGNAL ADD COLUMN IF NOT EXISTS CLOSED_AT TIMESTAMP_NTZ;
-- Add the reason code column to the exclusion table if it is not there yet.
ALTER TABLE CORE.CTRL_EXCLUSION ADD COLUMN IF NOT EXISTS CODE VARCHAR;
-- Add the event id column to the exclusion table if it is not there yet.
ALTER TABLE CORE.CTRL_EXCLUSION ADD COLUMN IF NOT EXISTS EVENT_ID NUMBER;
-- Add the active column to the chart settings table if it is not there yet.
ALTER TABLE CORE.CTRL_CHART_CONFIG ADD COLUMN IF NOT EXISTS IS_ACTIVE BOOLEAN;
-- Add the critical column to the chart settings table if it is not there yet.
ALTER TABLE CORE.CTRL_CHART_CONFIG ADD COLUMN IF NOT EXISTS IS_CRITICAL BOOLEAN;
-- Add the machine column to the chart settings table if it is not there yet.
ALTER TABLE CORE.CTRL_CHART_CONFIG ADD COLUMN IF NOT EXISTS MACHINE_ID VARCHAR;
-- Add the product column to the chart settings table if it is not there yet.
ALTER TABLE CORE.CTRL_CHART_CONFIG ADD COLUMN IF NOT EXISTS PRODUCT_ID VARCHAR;

-- Create the table that stores the app's settings as name and value pairs, if it is missing.
CREATE TABLE IF NOT EXISTS CORE.APP_CONFIG (
    -- The name of the setting.
    KEY    VARCHAR,
    -- The value of the setting, stored as flexible data.
    VALUE  VARIANT
);

-- Accounts and logins. The password is never saved, only a salted one-way hash; of a login only a hash of its token is saved.
-- Create the table that stores user accounts, if it is missing.
CREATE TABLE IF NOT EXISTS CORE.APP_USER (
    -- The email address of the user, which is required.
    EMAIL          VARCHAR       NOT NULL,
    -- The full name of the user, which is required.
    FULL_NAME      VARCHAR       NOT NULL,
    -- The salted one-way hash of the password (the password itself is never saved), which is required.
    PASSWORD_HASH  VARCHAR       NOT NULL,
    -- The time the account was created, which is required.
    CREATED_AT     TIMESTAMP_NTZ NOT NULL
);

-- Create the table that stores logins, if it is missing.
CREATE TABLE IF NOT EXISTS CORE.APP_SESSION (
    -- The hash of the login token (the token itself is never saved), which is required.
    TOKEN_HASH  VARCHAR       NOT NULL,
    -- The email address of the user who logged in, which is required.
    EMAIL       VARCHAR       NOT NULL,
    -- The time the login started, which is required.
    CREATED_AT  TIMESTAMP_NTZ NOT NULL,
    -- The time the login stops working, which is required.
    EXPIRES_AT  TIMESTAMP_NTZ NOT NULL
);

-- Create the table that stores the readings that users uploaded, if it is missing.
CREATE TABLE IF NOT EXISTS CORE.UPLOADED_READINGS (
    -- The machine the reading is from.
    MACHINE_ID  VARCHAR,
    -- The tag the reading is from.
    TAG         VARCHAR,
    -- The time of the reading.
    TS          TIMESTAMP_NTZ,
    -- The measured value, with up to 6 decimal places.
    VALUE       NUMBER(18,6),
    -- The quality code of the reading.
    QUALITY     NUMBER,
    -- The product that was running.
    PRODUCT_ID  VARCHAR,
    -- The lot that was running.
    LOT_ID      VARCHAR
);

-- ---------------------------------------------------------------- measurement view (uploaded rows only)
-- Exists from install. When the optional READINGS reference is bound, the reference callback replaces it with
-- a view that also includes the customer's rows; when the reference is removed, this definition comes back.

-- Add the lot column to the uploaded readings table if it is not there yet.
ALTER TABLE CORE.UPLOADED_READINGS ADD COLUMN IF NOT EXISTS LOT_ID VARCHAR;

-- Create or replace the view that shows all measurements in one standard shape.
CREATE OR REPLACE VIEW CORE.V_MEASUREMENT AS
-- Start the list of columns of the view.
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
    -- Leave the subgroup id empty because uploads have no subgroups.
    NULL::VARCHAR                    AS SUBGROUP_ID,
    -- Take the lot from the reading.
    s.LOT_ID                         AS LOT_ID,
    -- Leave the position in the subgroup empty.
    NULL::NUMBER                     AS SEQ_IN_SUBGROUP,
    -- Take the measured value.
    s.VALUE                          AS VALUE,
    -- Take the quality code.
    s.QUALITY                        AS QUALITY
-- Read the rows from the uploaded readings table.
FROM CORE.UPLOADED_READINGS s
-- Match each reading with its parameter, keeping readings that have none.
LEFT JOIN CORE.DIM_PARAMETER p
       -- Match on both the machine and the tag.
       ON p.MACHINE_ID = s.MACHINE_ID AND p.TAG = s.TAG;

-- Every event the charts read: the app's own FACT_EVENT rows. A deployment that has events of its own elsewhere (a machine state stream, say) adds them
-- here with UNION ALL; nothing else in the app changes.
-- Create or replace the view that shows every event the charts read.
CREATE OR REPLACE VIEW CORE.V_EVENT AS
-- Take the events from the app's own event table.
SELECT EVENT_ID, MACHINE_ID, EVENT_TYPE, STARTED_AT, ENDED_AT, NOTE FROM CORE.FACT_EVENT;

-- ---------------------------------------------------------------- application role

-- Create the role that the app's users get, if it does not exist yet.
CREATE APPLICATION ROLE IF NOT EXISTS app_public;
-- Allow that role to use the CORE schema.
GRANT USAGE ON SCHEMA CORE TO APPLICATION ROLE app_public;

-- Allow the role to read and change the parameter table.
GRANT SELECT, INSERT, UPDATE, DELETE ON TABLE CORE.DIM_PARAMETER TO APPLICATION ROLE app_public;
-- Allow the role to read and change the chart settings table.
GRANT SELECT, INSERT, UPDATE, DELETE ON TABLE CORE.CTRL_CHART_CONFIG TO APPLICATION ROLE app_public;
-- Allow the role to read and change the limits table.
GRANT SELECT, INSERT, UPDATE, DELETE ON TABLE CORE.CTRL_LIMITS TO APPLICATION ROLE app_public;
-- Allow the role to read and change the signal table.
GRANT SELECT, INSERT, UPDATE, DELETE ON TABLE CORE.CTRL_SIGNAL TO APPLICATION ROLE app_public;
-- Allow the role to read and change the chart rule table.
GRANT SELECT, INSERT, UPDATE, DELETE ON TABLE CORE.CTRL_CHART_RULE TO APPLICATION ROLE app_public;
-- Allow the role to read and change the exclusion table.
GRANT SELECT, INSERT, UPDATE, DELETE ON TABLE CORE.CTRL_EXCLUSION TO APPLICATION ROLE app_public;
-- Allow the role to read and change the event table.
GRANT SELECT, INSERT, UPDATE, DELETE ON TABLE CORE.FACT_EVENT TO APPLICATION ROLE app_public;
-- Allow the role to read and change the defect class table.
GRANT SELECT, INSERT, UPDATE, DELETE ON TABLE CORE.DIM_DEFECT_CLASS TO APPLICATION ROLE app_public;
-- Allow the role to read and change the defect count table.
GRANT SELECT, INSERT, UPDATE, DELETE ON TABLE CORE.INSPECTION_DEFECT_COUNT TO APPLICATION ROLE app_public;
-- Allow the role to read and change the study table.
GRANT SELECT, INSERT, UPDATE, DELETE ON TABLE CORE.MSA_STUDY TO APPLICATION ROLE app_public;
-- Allow the role to read and change the study readings table.
GRANT SELECT, INSERT, UPDATE, DELETE ON TABLE CORE.FACT_MSA_READING TO APPLICATION ROLE app_public;
-- Allow the role to read and add to the audit log, but not change it.
GRANT SELECT, INSERT ON TABLE CORE.AUDIT_LOG TO APPLICATION ROLE app_public;     
-- Allow the role to read and change the reaction plan table.
GRANT SELECT, INSERT, UPDATE, DELETE ON TABLE CORE.CTRL_REACTION_PLAN TO APPLICATION ROLE app_public;
-- Allow the role to read and change the notice table.
GRANT SELECT, INSERT, UPDATE, DELETE ON TABLE CORE.CTRL_CHART_NOTICE TO APPLICATION ROLE app_public;
-- Allow the role to read and add corrections, but not change them.
GRANT SELECT, INSERT ON TABLE CORE.CTRL_MEASUREMENT_CORRECTION TO APPLICATION ROLE app_public;
-- Allow the role to read and add pre-control decisions, but not change them.
GRANT SELECT, INSERT ON TABLE CORE.CTRL_PRECONTROL_DECISION TO APPLICATION ROLE app_public;
-- Allow the role to read and add control lots, but not change them.
GRANT SELECT, INSERT ON TABLE CORE.CTRL_CONTROL_LOT TO APPLICATION ROLE app_public;
-- Allow the role to read and change the limit revision table.
GRANT SELECT, INSERT, UPDATE, DELETE ON TABLE CORE.CTRL_LIMIT_REVISION TO APPLICATION ROLE app_public;
-- Allow the role to read and change the settings table.
GRANT SELECT, INSERT, UPDATE, DELETE ON TABLE CORE.APP_CONFIG TO APPLICATION ROLE app_public;
-- Allow the role to read and change the uploaded readings table.
GRANT SELECT, INSERT, UPDATE, DELETE ON TABLE CORE.UPLOADED_READINGS TO APPLICATION ROLE app_public;
-- Allow the role to read and add user accounts, but not change them.
GRANT SELECT, INSERT ON TABLE CORE.APP_USER TO APPLICATION ROLE app_public;
-- Allow the role to read, add and delete logins.
GRANT SELECT, INSERT, DELETE ON TABLE CORE.APP_SESSION TO APPLICATION ROLE app_public;

-- ---------------------------------------------------------------- reference callback
-- Binds the consumer's table to the reference, then creates the view over it. A view is created only once
-- its reference is bound (an unbound reference cannot be used). READINGS is optional: V_MEASUREMENT always
-- exists (uploaded rows), and is widened to include the customer's READINGS while that reference is bound.

-- Create or replace the procedure that connects the customer's own tables to the app.
CREATE OR REPLACE PROCEDURE CORE.REGISTER_REFERENCE(ref_name STRING, operation STRING, ref_or_alias STRING)
-- It returns a text message.
RETURNS STRING
-- It is written in SQL.
LANGUAGE SQL
-- The body of the procedure follows.
AS
-- Start the body of the procedure.
$$
-- Begin the block of statements.
BEGIN
    -- Check whether the table is being added.
    IF (UPPER(:operation) = 'ADD') THEN
        -- If so, tell Snowflake to bind the customer's table to the reference.
        SELECT SYSTEM$SET_REFERENCE(:ref_name, :ref_or_alias);
        -- Check whether the reference is the readings table.
        IF (UPPER(:ref_name) = 'READINGS') THEN
            -- If so, run a statement that is built from text.
            EXECUTE IMMEDIATE '
                CREATE OR REPLACE VIEW CORE.V_MEASUREMENT AS
                SELECT
                    HASH(s.MACHINE_ID, s.TAG, s.TS)  AS MEASUREMENT_ID,
                    p.PARAM_ID                       AS PARAM_ID,
                    s.MACHINE_ID                     AS MACHINE_ID,
                    s.PRODUCT_ID                     AS PRODUCT_ID,
                    s.TS                             AS MEASURED_AT,
                    NULL::VARCHAR                    AS SUBGROUP_ID,
                    s.LOT_ID                         AS LOT_ID,
                    NULL::NUMBER                     AS SEQ_IN_SUBGROUP,
                    s.VALUE                          AS VALUE,
                    s.QUALITY                        AS QUALITY
                FROM (
                    SELECT MACHINE_ID, TAG, TS, VALUE, QUALITY, NULL::VARCHAR AS PRODUCT_ID, NULL::VARCHAR AS LOT_ID FROM reference(''READINGS'')
                    UNION ALL
                    SELECT MACHINE_ID, TAG, TS, VALUE, QUALITY, PRODUCT_ID, LOT_ID FROM CORE.UPLOADED_READINGS
                ) s
                LEFT JOIN CORE.DIM_PARAMETER p
                       ON p.MACHINE_ID = s.MACHINE_ID AND p.TAG = s.TAG';
        -- Otherwise, check whether the reference is the inspections table.
        ELSEIF (UPPER(:ref_name) = 'INSPECTIONS') THEN
            -- If so, run a statement that is built from text.
            EXECUTE IMMEDIATE '
                CREATE OR REPLACE VIEW CORE.V_INSPECTION AS
                SELECT
                    HASH(i.MACHINE_ID, i.TAG, i.TS)  AS INSPECTION_ID,
                    p.PARAM_ID                       AS PARAM_ID,
                    i.TS                             AS INSPECTED_AT,
                    i.SAMPLE_SIZE                    AS SAMPLE_SIZE,
                    i.DEFECTIVES                     AS DEFECTIVES,
                    i.DEFECTS                        AS DEFECTS,
                    i.OPPORTUNITIES                  AS OPPORTUNITIES,
                    NULL::VARCHAR                    AS UNITS
                FROM reference(''INSPECTIONS'') i
                LEFT JOIN CORE.DIM_PARAMETER p
                       ON p.MACHINE_ID = i.MACHINE_ID AND p.TAG = i.TAG';
        -- Finish the check of the reference name.
        END IF;
    -- Otherwise, check whether the table is being removed.
    ELSEIF (UPPER(:operation) = 'REMOVE') THEN
        -- If so, tell Snowflake to remove the reference.
        SELECT SYSTEM$REMOVE_REFERENCE(:ref_name, :ref_or_alias);
        -- Check whether the reference is the readings table.
        IF (UPPER(:ref_name) = 'READINGS') THEN
            -- If so, run a statement that is built from text.
            EXECUTE IMMEDIATE '
                CREATE OR REPLACE VIEW CORE.V_MEASUREMENT AS
                SELECT
                    HASH(s.MACHINE_ID, s.TAG, s.TS)  AS MEASUREMENT_ID,
                    p.PARAM_ID                       AS PARAM_ID,
                    s.MACHINE_ID                     AS MACHINE_ID,
                    s.PRODUCT_ID                     AS PRODUCT_ID,
                    s.TS                             AS MEASURED_AT,
                    NULL::VARCHAR                    AS SUBGROUP_ID,
                    s.LOT_ID                         AS LOT_ID,
                    NULL::NUMBER                     AS SEQ_IN_SUBGROUP,
                    s.VALUE                          AS VALUE,
                    s.QUALITY                        AS QUALITY
                FROM CORE.UPLOADED_READINGS s
                LEFT JOIN CORE.DIM_PARAMETER p
                       ON p.MACHINE_ID = s.MACHINE_ID AND p.TAG = s.TAG';
        -- Otherwise, check whether the reference is the inspections table.
        ELSEIF (UPPER(:ref_name) = 'INSPECTIONS') THEN
            -- If so, drop the inspection view.
            DROP VIEW IF EXISTS CORE.V_INSPECTION;
        -- Finish the check of the reference name.
        END IF;
    -- Otherwise, check whether all references are being cleared.
    ELSEIF (UPPER(:operation) = 'CLEAR') THEN
        -- If so, tell Snowflake to remove all references of that name.
        SELECT SYSTEM$REMOVE_ALL_REFERENCES(:ref_name);
        -- Check whether the reference is the readings table.
        IF (UPPER(:ref_name) = 'READINGS') THEN
            -- If so, run a statement that is built from text.
            EXECUTE IMMEDIATE '
                CREATE OR REPLACE VIEW CORE.V_MEASUREMENT AS
                SELECT
                    HASH(s.MACHINE_ID, s.TAG, s.TS)  AS MEASUREMENT_ID,
                    p.PARAM_ID                       AS PARAM_ID,
                    s.MACHINE_ID                     AS MACHINE_ID,
                    s.PRODUCT_ID                     AS PRODUCT_ID,
                    s.TS                             AS MEASURED_AT,
                    NULL::VARCHAR                    AS SUBGROUP_ID,
                    s.LOT_ID                         AS LOT_ID,
                    NULL::NUMBER                     AS SEQ_IN_SUBGROUP,
                    s.VALUE                          AS VALUE,
                    s.QUALITY                        AS QUALITY
                FROM CORE.UPLOADED_READINGS s
                LEFT JOIN CORE.DIM_PARAMETER p
                       ON p.MACHINE_ID = s.MACHINE_ID AND p.TAG = s.TAG';
        -- Otherwise, check whether the reference is the inspections table.
        ELSEIF (UPPER(:ref_name) = 'INSPECTIONS') THEN
            -- If so, drop the inspection view.
            DROP VIEW IF EXISTS CORE.V_INSPECTION;
        -- Finish the check of the reference name.
        END IF;
    -- Otherwise the operation is not known.
    ELSE
        -- Return a message that names the unknown operation.
        RETURN 'unknown operation: ' || operation;
    -- Finish the check of the operation.
    END IF;
    -- Return OK to say that everything worked.
    RETURN 'OK';
-- End the block.
END;
-- End the body of the procedure.
$$;

-- Allow the app role to call this procedure.
GRANT USAGE ON PROCEDURE CORE.REGISTER_REFERENCE(STRING, STRING, STRING) TO APPLICATION ROLE app_public;

-- ---------------------------------------------------------------- compute pool, service, grants
-- Called by the consumer after privileges are granted and the app has USAGE on the warehouse:  CALL core.start_app('<warehouse>');   Safe to call again (IF NOT EXISTS).

-- Create or replace the procedure that starts the app, given the name of a warehouse.
CREATE OR REPLACE PROCEDURE CORE.START_APP(warehouse_name STRING)
-- It returns a text message.
RETURNS STRING
-- It is written in SQL.
LANGUAGE SQL
-- It runs with the rights of its owner, not of the caller.
EXECUTE AS OWNER
-- The body of the procedure follows.
AS
-- Start the body of the procedure.
$$
-- Start the list of variables.
DECLARE
    -- A variable that will hold the name of the compute pool.
    pool_name STRING;
-- Begin the block of statements.
BEGIN
    -- Check that the warehouse name has only letters, digits and underscores.
    IF (NOT REGEXP_LIKE(:warehouse_name, '[A-Za-z0-9_]+')) THEN
        -- If it does not, stop and return a message that says why.
        RETURN 'warehouse_name must be an unquoted identifier (letters, digits, underscore)';
    -- Finish the check.
    END IF;
    -- Build the compute pool name from the database name.
    pool_name := (SELECT CURRENT_DATABASE()) || '_COMPUTE_POOL';

    -- Create the compute pool (a machine to run the app on) if it does not exist yet.
    CREATE COMPUTE POOL IF NOT EXISTS IDENTIFIER(:pool_name)
        -- Use at least one machine.
        MIN_NODES = 1
        -- Use at most one machine.
        MAX_NODES = 1
        -- Use the smallest kind of machine.
        INSTANCE_FAMILY = CPU_X64_XS
        -- Start the machine again automatically when it is needed.
        AUTO_RESUME = TRUE;

    -- Run a statement that is built from text.
    EXECUTE IMMEDIATE
        -- Create the app's service in that compute pool, if it does not exist yet.
        'CREATE SERVICE IF NOT EXISTS CORE.SPC_SERVICE IN COMPUTE POOL ' || :pool_name ||
        -- Read the service settings from the specification file.
        ' FROM SPECIFICATION_TEMPLATE_FILE = ''/services/spc_service.yaml''' ||
        -- Pass the warehouse name into the specification.
        ' USING (warehouse_name => ''' || :warehouse_name || ''')' ||
        -- Tell the service which warehouse to use for its queries.
        ' QUERY_WAREHOUSE = ' || :warehouse_name;

    -- Allow the app role to use the service's endpoints.
    GRANT SERVICE ROLE CORE.SPC_SERVICE!ALL_ENDPOINTS_USAGE TO APPLICATION ROLE app_public;
    -- Return OK to say that everything worked.
    RETURN 'OK';
-- End the block.
END;
-- End the body of the procedure.
$$;

-- Allow the app role to call this procedure.
GRANT USAGE ON PROCEDURE CORE.START_APP(STRING) TO APPLICATION ROLE app_public;
