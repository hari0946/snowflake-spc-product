-- Native App setup script. Objects only; no other logic.
--
-- NOT INCLUDED YET (details not supplied; waiting for the product owner):
--   * APP_CONFIG seed rows GOOD_QUALITY_CODES, MAX_ROWS, WAREHOUSE (values not specified)
--   * the application role name is a PLACEHOLDER (app_public); GOOD_QUALITY_CODES is missing from the
--     service environment (see services/spc_service.yaml)

CREATE SCHEMA IF NOT EXISTS CORE;

-- ---------------------------------------------------------------- app-owned tables

CREATE TABLE IF NOT EXISTS CORE.DIM_PARAMETER (
    PARAM_ID      NUMBER AUTOINCREMENT,
    MACHINE_ID    VARCHAR,
    TAG           VARCHAR,
    UOM           VARCHAR,
    LSL           FLOAT,
    USL           FLOAT,
    TARGET        FLOAT,
    RESOLUTION    FLOAT,
    IS_ONE_SIDED  BOOLEAN,
    IS_CONTROL_MATERIAL  BOOLEAN,
    EXPECTED_DRIFT       BOOLEAN,
    IS_CUSTOMER_CRITICAL BOOLEAN
);

CREATE TABLE IF NOT EXISTS CORE.CTRL_CHART_CONFIG (
    CHART_ID          NUMBER AUTOINCREMENT,
    PARAM_ID          NUMBER,
    CHART_TYPE        VARCHAR,
    SUBGROUP_MODE     VARCHAR,
    SUBGROUP_SIZE     NUMBER,
    SUBGROUP_SECONDS  NUMBER,
    RULE_SET          VARCHAR,
    BASELINE_FROM     TIMESTAMP_NTZ,
    BASELINE_TO       TIMESTAMP_NTZ,
    LAMBDA            FLOAT,
    EWMA_L            FLOAT,
    CUSUM_K           FLOAT,
    CUSUM_H           FLOAT,
    IS_ACTIVE         BOOLEAN,
    IS_CRITICAL       BOOLEAN,
    MACHINE_ID        VARCHAR,
    PRODUCT_ID        VARCHAR
);

CREATE TABLE IF NOT EXISTS CORE.CTRL_LIMITS (
    LIMIT_ID          NUMBER AUTOINCREMENT,
    CHART_ID          NUMBER,
    CL                FLOAT,
    UCL               FLOAT,
    LCL               FLOAT,
    SIGMA             FLOAT,
    SIGMA_METHOD      VARCHAR,
    N_POINTS          NUMBER,
    LIMIT_SOURCE      VARCHAR,
    VALID_FROM        TIMESTAMP_NTZ,
    VALID_TO          TIMESTAMP_NTZ,
    LOCKED_BY         VARCHAR,
    LOCKED_AT         TIMESTAMP_NTZ,
    CONSTANTS_VERSION VARCHAR,
    SOURCE_QUERY_ID   VARCHAR,
    BASELINE_FROM     TIMESTAMP_NTZ,
    BASELINE_TO       TIMESTAMP_NTZ
);

CREATE TABLE IF NOT EXISTS CORE.CTRL_SIGNAL (
    SIGNAL_ID          NUMBER AUTOINCREMENT,
    CHART_ID           NUMBER,
    POINT_ID           NUMBER,
    RULE_CODE          VARCHAR,
    SIDE               VARCHAR,
    SEVERITY           VARCHAR,
    PATTERN_POINT_IDS  ARRAY,
    LIMIT_ID           NUMBER,
    DETECTED_AT        TIMESTAMP_NTZ,
    ACKNOWLEDGED_BY    VARCHAR,
    ACKNOWLEDGED_AT    TIMESTAMP_NTZ,
    ACKNOWLEDGE_NOTE   VARCHAR,
    STATUS             VARCHAR,
    CAUSE_CODE         VARCHAR,
    ACTION_TEXT        VARCHAR,
    VERIFICATION       VARCHAR,
    CLOSED_BY          VARCHAR,
    CLOSED_AT          TIMESTAMP_NTZ
);

CREATE TABLE IF NOT EXISTS CORE.CTRL_CHART_RULE (
    CHART_ID   NUMBER,
    RULE_CODE  VARCHAR,
    ENABLED    BOOLEAN,
    PARAMS     VARIANT
);

CREATE TABLE IF NOT EXISTS CORE.CTRL_EXCLUSION (
    MEASUREMENT_ID  NUMBER,
    REASON          VARCHAR,
    EXCLUDED_BY     VARCHAR,
    EXCLUDED_AT     TIMESTAMP_NTZ,
    CODE            VARCHAR,
    EVENT_ID        NUMBER
);

CREATE TABLE IF NOT EXISTS CORE.FACT_EVENT (
    EVENT_ID    NUMBER AUTOINCREMENT,
    MACHINE_ID  VARCHAR,
    EVENT_TYPE  VARCHAR,
    STARTED_AT  TIMESTAMP_NTZ,
    ENDED_AT    TIMESTAMP_NTZ,
    NOTE        VARCHAR
);

CREATE TABLE IF NOT EXISTS CORE.DIM_DEFECT_CLASS (
    DEFECT_CLASS_ID  NUMBER AUTOINCREMENT,
    PARAM_ID         NUMBER,
    NAME             VARCHAR,
    WEIGHT           FLOAT
);

CREATE TABLE IF NOT EXISTS CORE.INSPECTION_DEFECT_COUNT (
    INSPECTION_ID    NUMBER,
    DEFECT_CLASS_ID  NUMBER,
    DEFECT_COUNT     NUMBER
);

CREATE TABLE IF NOT EXISTS CORE.MSA_STUDY (
    STUDY_ID      NUMBER AUTOINCREMENT,
    PARAM_ID      NUMBER,
    STUDY_TYPE    VARCHAR,
    STUDY_DATE    DATE,
    N_PARTS       NUMBER,
    N_OPERATORS   NUMBER,
    N_TRIALS      NUMBER
);

CREATE TABLE IF NOT EXISTS CORE.FACT_MSA_READING (
    STUDY_ID         NUMBER,
    PART_NO          NUMBER,
    OPERATOR_ID      VARCHAR,
    TRIAL_NO         NUMBER,
    VALUE            FLOAT,
    RATING           FLOAT,
    REFERENCE_VALUE  FLOAT
);

-- Every write route appends one row. DETAILS holds the request-specific facts (ids, values, reasons).
CREATE TABLE IF NOT EXISTS CORE.AUDIT_LOG (
    AUDIT_ID     NUMBER AUTOINCREMENT,
    EVENT_AT     TIMESTAMP_NTZ,
    ACTOR        VARCHAR,
    ACTOR_ROLE   VARCHAR,
    ACTION       VARCHAR,
    ENTITY_TYPE  VARCHAR,
    ENTITY_ID    VARCHAR,
    DETAILS      VARIANT,
    QUERY_ID     VARCHAR
);

-- Ordered reaction steps per chart and signal severity; a chart cannot be activated without a plan.
CREATE TABLE IF NOT EXISTS CORE.CTRL_MEASUREMENT_CORRECTION (
    CORRECTION_ID   NUMBER AUTOINCREMENT,
    MEASUREMENT_ID  NUMBER,
    ORIGINAL_VALUE  FLOAT,
    NEW_VALUE       FLOAT,
    REASON          VARCHAR,
    CORRECTED_BY    VARCHAR,
    CORRECTED_AT    TIMESTAMP_NTZ
);

-- Pre-control decisions (go / adjust / stop): their own log, never CTRL_SIGNAL (pre-control is not a statistical control chart).
CREATE TABLE IF NOT EXISTS CORE.CTRL_PRECONTROL_DECISION (
    DECISION_ID     NUMBER AUTOINCREMENT,
    PARAM_ID        NUMBER,
    MEASUREMENT_ID  NUMBER,
    DECIDED_FOR_AT  TIMESTAMP_NTZ,
    COLOUR          VARCHAR,
    DECISION        VARCHAR,
    LOGGED_BY       VARCHAR,
    LOGGED_AT       TIMESTAMP_NTZ
);

CREATE TABLE IF NOT EXISTS CORE.CTRL_CONTROL_LOT (
    LOT_ID         VARCHAR,
    PARAM_ID       NUMBER,
    LEVEL_ID       VARCHAR,
    ASSIGNED_MEAN  FLOAT,
    ASSIGNED_SD    FLOAT,
    VALID_FROM     TIMESTAMP_NTZ,
    VALID_TO       TIMESTAMP_NTZ,
    SOURCE         VARCHAR,
    REASON         VARCHAR,
    CREATED_BY     VARCHAR,
    CREATED_AT     TIMESTAMP_NTZ
);

CREATE TABLE IF NOT EXISTS CORE.CTRL_CHART_NOTICE (
    NOTICE_ID   NUMBER AUTOINCREMENT,
    CHART_ID    NUMBER,
    LIMIT_ID    NUMBER,
    KIND        VARCHAR,
    DETAILS     VARIANT,
    CREATED_AT  TIMESTAMP_NTZ,
    CREATED_BY  VARCHAR
);

CREATE TABLE IF NOT EXISTS CORE.CTRL_REACTION_PLAN (
    CHART_ID   NUMBER,
    SEVERITY   VARCHAR,
    STEP_NO    NUMBER,
    STEP_TEXT  VARCHAR
);

-- Requests to revise frozen limits after a real process change (pending approval on critical charts).
CREATE TABLE IF NOT EXISTS CORE.CTRL_LIMIT_REVISION (
    REVISION_ID      NUMBER AUTOINCREMENT,
    CHART_ID         NUMBER,
    REQUESTED_BY     VARCHAR,
    REQUESTED_AT     TIMESTAMP_NTZ,
    STATUS           VARCHAR,
    CHANGE_EVENT_ID  NUMBER,
    JUSTIFICATION    VARCHAR,
    BASELINE_FROM    TIMESTAMP_NTZ,
    BASELINE_TO      TIMESTAMP_NTZ,
    APPROVED_BY      VARCHAR,
    APPROVED_AT      TIMESTAMP_NTZ,
    LIMIT_ID         NUMBER
);

-- Columns added after the first release (idempotent: a no-op on a fresh install).
ALTER TABLE CORE.DIM_PARAMETER ADD COLUMN IF NOT EXISTS IS_CONTROL_MATERIAL BOOLEAN;
ALTER TABLE CORE.DIM_PARAMETER ADD COLUMN IF NOT EXISTS EXPECTED_DRIFT BOOLEAN;
ALTER TABLE CORE.DIM_PARAMETER ADD COLUMN IF NOT EXISTS IS_CUSTOMER_CRITICAL BOOLEAN;
ALTER TABLE CORE.CTRL_LIMITS ADD COLUMN IF NOT EXISTS BASELINE_FROM TIMESTAMP_NTZ;
ALTER TABLE CORE.CTRL_LIMITS ADD COLUMN IF NOT EXISTS BASELINE_TO TIMESTAMP_NTZ;
ALTER TABLE CORE.CTRL_SIGNAL ADD COLUMN IF NOT EXISTS ACKNOWLEDGED_BY VARCHAR;
ALTER TABLE CORE.CTRL_SIGNAL ADD COLUMN IF NOT EXISTS ACKNOWLEDGED_AT TIMESTAMP_NTZ;
ALTER TABLE CORE.CTRL_SIGNAL ADD COLUMN IF NOT EXISTS ACKNOWLEDGE_NOTE VARCHAR;
ALTER TABLE CORE.CTRL_SIGNAL ADD COLUMN IF NOT EXISTS STATUS VARCHAR;
ALTER TABLE CORE.CTRL_SIGNAL ADD COLUMN IF NOT EXISTS CAUSE_CODE VARCHAR;
ALTER TABLE CORE.CTRL_SIGNAL ADD COLUMN IF NOT EXISTS ACTION_TEXT VARCHAR;
ALTER TABLE CORE.CTRL_SIGNAL ADD COLUMN IF NOT EXISTS VERIFICATION VARCHAR;
ALTER TABLE CORE.CTRL_SIGNAL ADD COLUMN IF NOT EXISTS CLOSED_BY VARCHAR;
ALTER TABLE CORE.CTRL_SIGNAL ADD COLUMN IF NOT EXISTS CLOSED_AT TIMESTAMP_NTZ;
ALTER TABLE CORE.CTRL_EXCLUSION ADD COLUMN IF NOT EXISTS CODE VARCHAR;
ALTER TABLE CORE.CTRL_EXCLUSION ADD COLUMN IF NOT EXISTS EVENT_ID NUMBER;
ALTER TABLE CORE.CTRL_CHART_CONFIG ADD COLUMN IF NOT EXISTS IS_ACTIVE BOOLEAN;
ALTER TABLE CORE.CTRL_CHART_CONFIG ADD COLUMN IF NOT EXISTS IS_CRITICAL BOOLEAN;
ALTER TABLE CORE.CTRL_CHART_CONFIG ADD COLUMN IF NOT EXISTS MACHINE_ID VARCHAR;
ALTER TABLE CORE.CTRL_CHART_CONFIG ADD COLUMN IF NOT EXISTS PRODUCT_ID VARCHAR;

CREATE TABLE IF NOT EXISTS CORE.APP_CONFIG (
    KEY    VARCHAR,
    VALUE  VARIANT
);

-- Accounts and logins. The password is never saved, only a salted one-way hash; of a login only a hash of its token is saved.
CREATE TABLE IF NOT EXISTS CORE.APP_USER (
    EMAIL          VARCHAR       NOT NULL,
    FULL_NAME      VARCHAR       NOT NULL,
    PASSWORD_HASH  VARCHAR       NOT NULL,
    CREATED_AT     TIMESTAMP_NTZ NOT NULL
);

CREATE TABLE IF NOT EXISTS CORE.APP_SESSION (
    TOKEN_HASH  VARCHAR       NOT NULL,
    EMAIL       VARCHAR       NOT NULL,
    CREATED_AT  TIMESTAMP_NTZ NOT NULL,
    EXPIRES_AT  TIMESTAMP_NTZ NOT NULL
);

CREATE TABLE IF NOT EXISTS CORE.UPLOADED_READINGS (
    MACHINE_ID  VARCHAR,
    TAG         VARCHAR,
    TS          TIMESTAMP_NTZ,
    VALUE       NUMBER(18,6),
    QUALITY     NUMBER,
    PRODUCT_ID  VARCHAR,
    LOT_ID      VARCHAR
);

-- ---------------------------------------------------------------- measurement view (uploaded rows only)
-- Exists from install. When the optional READINGS reference is bound, the reference callback replaces it with
-- a view that also includes the customer's rows; when the reference is removed, this definition comes back.

ALTER TABLE CORE.UPLOADED_READINGS ADD COLUMN IF NOT EXISTS LOT_ID VARCHAR;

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
       ON p.MACHINE_ID = s.MACHINE_ID AND p.TAG = s.TAG;

-- Every event the charts read: the app's own FACT_EVENT rows. A deployment that has events of its own elsewhere (a machine state stream, say) adds them
-- here with UNION ALL; nothing else in the app changes.
CREATE OR REPLACE VIEW CORE.V_EVENT AS
SELECT EVENT_ID, MACHINE_ID, EVENT_TYPE, STARTED_AT, ENDED_AT, NOTE FROM CORE.FACT_EVENT;

-- ---------------------------------------------------------------- application role

CREATE APPLICATION ROLE IF NOT EXISTS app_public;
GRANT USAGE ON SCHEMA CORE TO APPLICATION ROLE app_public;

GRANT SELECT, INSERT, UPDATE, DELETE ON TABLE CORE.DIM_PARAMETER TO APPLICATION ROLE app_public;
GRANT SELECT, INSERT, UPDATE, DELETE ON TABLE CORE.CTRL_CHART_CONFIG TO APPLICATION ROLE app_public;
GRANT SELECT, INSERT, UPDATE, DELETE ON TABLE CORE.CTRL_LIMITS TO APPLICATION ROLE app_public;
GRANT SELECT, INSERT, UPDATE, DELETE ON TABLE CORE.CTRL_SIGNAL TO APPLICATION ROLE app_public;
GRANT SELECT, INSERT, UPDATE, DELETE ON TABLE CORE.CTRL_CHART_RULE TO APPLICATION ROLE app_public;
GRANT SELECT, INSERT, UPDATE, DELETE ON TABLE CORE.CTRL_EXCLUSION TO APPLICATION ROLE app_public;
GRANT SELECT, INSERT, UPDATE, DELETE ON TABLE CORE.FACT_EVENT TO APPLICATION ROLE app_public;
GRANT SELECT, INSERT, UPDATE, DELETE ON TABLE CORE.DIM_DEFECT_CLASS TO APPLICATION ROLE app_public;
GRANT SELECT, INSERT, UPDATE, DELETE ON TABLE CORE.INSPECTION_DEFECT_COUNT TO APPLICATION ROLE app_public;
GRANT SELECT, INSERT, UPDATE, DELETE ON TABLE CORE.MSA_STUDY TO APPLICATION ROLE app_public;
GRANT SELECT, INSERT, UPDATE, DELETE ON TABLE CORE.FACT_MSA_READING TO APPLICATION ROLE app_public;
GRANT SELECT, INSERT ON TABLE CORE.AUDIT_LOG TO APPLICATION ROLE app_public;     
GRANT SELECT, INSERT, UPDATE, DELETE ON TABLE CORE.CTRL_REACTION_PLAN TO APPLICATION ROLE app_public;
GRANT SELECT, INSERT, UPDATE, DELETE ON TABLE CORE.CTRL_CHART_NOTICE TO APPLICATION ROLE app_public;
GRANT SELECT, INSERT ON TABLE CORE.CTRL_MEASUREMENT_CORRECTION TO APPLICATION ROLE app_public;
GRANT SELECT, INSERT ON TABLE CORE.CTRL_PRECONTROL_DECISION TO APPLICATION ROLE app_public;
GRANT SELECT, INSERT ON TABLE CORE.CTRL_CONTROL_LOT TO APPLICATION ROLE app_public;
GRANT SELECT, INSERT, UPDATE, DELETE ON TABLE CORE.CTRL_LIMIT_REVISION TO APPLICATION ROLE app_public;
GRANT SELECT, INSERT, UPDATE, DELETE ON TABLE CORE.APP_CONFIG TO APPLICATION ROLE app_public;
GRANT SELECT, INSERT, UPDATE, DELETE ON TABLE CORE.UPLOADED_READINGS TO APPLICATION ROLE app_public;
GRANT SELECT, INSERT ON TABLE CORE.APP_USER TO APPLICATION ROLE app_public;
GRANT SELECT, INSERT, DELETE ON TABLE CORE.APP_SESSION TO APPLICATION ROLE app_public;

-- ---------------------------------------------------------------- reference callback
-- Binds the consumer's table to the reference, then creates the view over it. A view is created only once
-- its reference is bound (an unbound reference cannot be used). READINGS is optional: V_MEASUREMENT always
-- exists (uploaded rows), and is widened to include the customer's READINGS while that reference is bound.

CREATE OR REPLACE PROCEDURE CORE.REGISTER_REFERENCE(ref_name STRING, operation STRING, ref_or_alias STRING)
RETURNS STRING
LANGUAGE SQL
AS
$$
BEGIN
    IF (UPPER(:operation) = 'ADD') THEN
        SELECT SYSTEM$SET_REFERENCE(:ref_name, :ref_or_alias);
        IF (UPPER(:ref_name) = 'READINGS') THEN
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
        ELSEIF (UPPER(:ref_name) = 'INSPECTIONS') THEN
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
        END IF;
    ELSEIF (UPPER(:operation) = 'REMOVE') THEN
        SELECT SYSTEM$REMOVE_REFERENCE(:ref_name, :ref_or_alias);
        IF (UPPER(:ref_name) = 'READINGS') THEN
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
        ELSEIF (UPPER(:ref_name) = 'INSPECTIONS') THEN
            DROP VIEW IF EXISTS CORE.V_INSPECTION;
        END IF;
    ELSEIF (UPPER(:operation) = 'CLEAR') THEN
        SELECT SYSTEM$REMOVE_ALL_REFERENCES(:ref_name);
        IF (UPPER(:ref_name) = 'READINGS') THEN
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
        ELSEIF (UPPER(:ref_name) = 'INSPECTIONS') THEN
            DROP VIEW IF EXISTS CORE.V_INSPECTION;
        END IF;
    ELSE
        RETURN 'unknown operation: ' || operation;
    END IF;
    RETURN 'OK';
END;
$$;

GRANT USAGE ON PROCEDURE CORE.REGISTER_REFERENCE(STRING, STRING, STRING) TO APPLICATION ROLE app_public;

-- ---------------------------------------------------------------- compute pool, service, grants
-- Called by the consumer after privileges are granted and the app has USAGE on the warehouse:  CALL core.start_app('<warehouse>');   Safe to call again (IF NOT EXISTS).

CREATE OR REPLACE PROCEDURE CORE.START_APP(warehouse_name STRING)
RETURNS STRING
LANGUAGE SQL
EXECUTE AS OWNER
AS
$$
DECLARE
    pool_name STRING;
BEGIN
    IF (NOT REGEXP_LIKE(:warehouse_name, '[A-Za-z0-9_]+')) THEN
        RETURN 'warehouse_name must be an unquoted identifier (letters, digits, underscore)';
    END IF;
    pool_name := (SELECT CURRENT_DATABASE()) || '_COMPUTE_POOL';

    CREATE COMPUTE POOL IF NOT EXISTS IDENTIFIER(:pool_name)
        MIN_NODES = 1
        MAX_NODES = 1
        INSTANCE_FAMILY = CPU_X64_XS
        AUTO_RESUME = TRUE;

    EXECUTE IMMEDIATE
        'CREATE SERVICE IF NOT EXISTS CORE.SPC_SERVICE IN COMPUTE POOL ' || :pool_name ||
        ' FROM SPECIFICATION_TEMPLATE_FILE = ''/services/spc_service.yaml''' ||
        ' USING (warehouse_name => ''' || :warehouse_name || ''')' ||
        ' QUERY_WAREHOUSE = ' || :warehouse_name;

    GRANT SERVICE ROLE CORE.SPC_SERVICE!ALL_ENDPOINTS_USAGE TO APPLICATION ROLE app_public;
    RETURN 'OK';
END;
$$;

GRANT USAGE ON PROCEDURE CORE.START_APP(STRING) TO APPLICATION ROLE app_public;
