-- The factory schema was first called RAW; it was found renamed to BRONZE on 2026-12-07.
-- The real factory data (FACTORY_DB.BRONZE) as readings, inspections and events of the app, in SPC_APP.DEV. ADDITIVE: new views, two new parameter rows, read-only grants.
-- Nothing in FACTORY_DB is changed (only SELECT is granted), and no existing row of the app is changed or deleted.
-- Choices made with the product owner (2026-12-02): scrap plus rework count as defective; the machine is called OP20; groups of 10 minutes; every FAULTED period of
-- the OP20 state is one event. The messages carry no product, so their readings carry the label NOT_RECORDED, and no quality code, so they are marked 192 (good).
-- Use the ACCOUNTADMIN role for the next four permissions.
USE ROLE ACCOUNTADMIN;
-- Allow the SPC_ADMIN role to use the factory database.
GRANT USAGE ON DATABASE FACTORY_DB TO ROLE SPC_ADMIN;
-- Allow it to use the factory schema.
GRANT USAGE ON SCHEMA FACTORY_DB.BRONZE TO ROLE SPC_ADMIN;
-- Allow it to read the production stream table.
GRANT SELECT ON TABLE FACTORY_DB.BRONZE.MQTT_PRODUCTION_STREAM TO ROLE SPC_ADMIN;
-- Allow it to read the OPC UA stream table.
GRANT SELECT ON TABLE FACTORY_DB.BRONZE.OPCUA_OP20_STREAM TO ROLE SPC_ADMIN;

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

-- One row per LINE_STATUS message, times in UTC.
-- Create or replace the view that shows one row for each line status message.
CREATE OR REPLACE VIEW SPC_APP.DEV.FACTORY_LINE_MESSAGE AS
-- Take the event time in UTC.
SELECT CONVERT_TIMEZONE('UTC', EVENT_TIME)::TIMESTAMP_NTZ AS TS,
       -- Read the good count from the message text.
       PARSE_JSON(PAYLOAD):good_count::NUMBER AS GOOD,
       -- Read the total produced count.
       PARSE_JSON(PAYLOAD):total_produced::NUMBER AS TOTAL,
       -- Read the scrap count.
       PARSE_JSON(PAYLOAD):scrap_count::NUMBER AS SCRAP,
       -- Read the rework count.
       PARSE_JSON(PAYLOAD):rework_count::NUMBER AS REWORK,
       -- Read the parts per hour.
       PARSE_JSON(PAYLOAD):parts_per_hour::FLOAT AS PARTS_PER_HOUR
-- Read from the factory's production stream.
FROM FACTORY_DB.BRONZE.MQTT_PRODUCTION_STREAM
-- Keep only line status messages that have a time.
WHERE PARSE_JSON(PAYLOAD):event_type::STRING = 'LINE_STATUS' AND EVENT_TIME IS NOT NULL;

-- The readings: parts per hour of each message.
-- Create or replace the view of readings, which are the parts per hour of each message.
CREATE OR REPLACE VIEW SPC_APP.DEV.FACTORY_READINGS AS
-- Give each reading the machine OP20, the tag LINE_STATUS, the time, the value, a good quality code and the label NOT_RECORDED.
SELECT 'OP20' AS MACHINE_ID, 'LINE_STATUS' AS TAG, TS, PARTS_PER_HOUR::NUMBER(18,6) AS VALUE, 192 AS QUALITY, 'NOT_RECORDED' AS PRODUCT_ID
-- Read from the line message view.
FROM SPC_APP.DEV.FACTORY_LINE_MESSAGE
-- Keep only messages that have a parts per hour value.
WHERE PARTS_PER_HOUR IS NOT NULL;

-- What each message added to the running totals. A total that drops is a restart from zero: the new value is then what was added.
-- Create or replace the view of what each message added to the running totals.
CREATE OR REPLACE VIEW SPC_APP.DEV.FACTORY_LINE_INCREMENT AS
-- Take the time.
SELECT TS,
       -- Work out the new total, which is the whole value if the total dropped (a restart).
       IFF(TOTAL >= P_TOTAL, TOTAL - P_TOTAL, TOTAL) AS D_TOTAL,
       -- Work out the new scrap in the same way.
       IFF(SCRAP >= P_SCRAP, SCRAP - P_SCRAP, SCRAP) AS D_SCRAP,
       -- Work out the new rework in the same way.
       IFF(REWORK >= P_REWORK, REWORK - P_REWORK, REWORK) AS D_REWORK
-- Read from a list that also holds the previous message's values.
FROM (SELECT TS, TOTAL, SCRAP, REWORK,
             -- Look up the previous total, scrap and rework in time order.
             LAG(TOTAL) OVER (ORDER BY TS) AS P_TOTAL, LAG(SCRAP) OVER (ORDER BY TS) AS P_SCRAP, LAG(REWORK) OVER (ORDER BY TS) AS P_REWORK
      -- Take them from the line message view.
      FROM SPC_APP.DEV.FACTORY_LINE_MESSAGE)
-- Keep only messages that have a previous message.
WHERE P_TOTAL IS NOT NULL AND P_SCRAP IS NOT NULL AND P_REWORK IS NOT NULL;

-- The inspections: items made in each 10 minutes, and how many of them were scrap or rework.
-- Create or replace the view of inspections: items made in each 10 minutes.
CREATE OR REPLACE VIEW SPC_APP.DEV.FACTORY_INSPECTIONS AS
-- Give each row the machine, tag and the start of its 10 minute slice.
SELECT 'OP20' AS MACHINE_ID, 'LINE_STATUS' AS TAG, TIME_SLICE(TS, 10, 'MINUTE', 'START') AS TS,
       -- Add up the items made, the scrap and rework as defectives and defects, and leave the opportunities empty.
       SUM(D_TOTAL) AS SAMPLE_SIZE, SUM(D_SCRAP + D_REWORK) AS DEFECTIVES, SUM(D_SCRAP + D_REWORK) AS DEFECTS, NULL::NUMBER AS OPPORTUNITIES
-- Read from the increments view.
FROM SPC_APP.DEV.FACTORY_LINE_INCREMENT
-- Group the rows by their 10 minute slice.
GROUP BY TIME_SLICE(TS, 10, 'MINUTE', 'START')
-- Keep only slices with at least one item made.
HAVING SUM(D_TOTAL) >= 1;

-- The events: each FAULTED period of OP20, from its first message until the state changes (open when it has not changed yet). The TEST_ROW message is left out.
-- Create or replace the view of events: each FAULTED period of OP20.
CREATE OR REPLACE VIEW SPC_APP.DEV.FACTORY_EVENT AS
-- Start with a list named s.
WITH s AS (
    -- Take the time in UTC and the state.
    SELECT CONVERT_TIMEZONE('UTC', EVENT_TIME)::TIMESTAMP_NTZ AS TS, STATE
    -- Read from the OPC UA stream.
    FROM FACTORY_DB.BRONZE.OPCUA_OP20_STREAM
    -- Keep only rows that have a time and are not the test row.
    WHERE EVENT_TIME IS NOT NULL AND STATE <> 'TEST_ROW'),
-- Add a list c that holds the previous state of each row.
c AS (SELECT TS, STATE, LAG(STATE) OVER (ORDER BY TS) AS PREV_STATE FROM s),
-- Add a list b that keeps only rows where the state changed, with the time of the next change.
b AS (SELECT TS, STATE, LEAD(TS) OVER (ORDER BY TS) AS NEXT_TS FROM c WHERE PREV_STATE IS NULL OR STATE <> PREV_STATE)
-- Build one event for each period, with an id, the machine, the type, the start and the end.
SELECT HASH('OP20', 'FAULTED', TS) AS EVENT_ID, 'OP20' AS MACHINE_ID, 'FAULTED' AS EVENT_TYPE, TS AS STARTED_AT, NEXT_TS AS ENDED_AT,
       -- Add a note that tells where the event came from.
       'OP20 state FAULTED (OPC UA)' AS NOTE
-- Keep only the FAULTED periods.
FROM b WHERE STATE = 'FAULTED';

-- What the app reads: its own rows, plus the factory's.
-- Create or replace the view of everything the app reads as events.
CREATE OR REPLACE VIEW SPC_APP.DEV.V_EVENT AS
-- Take the app's own events.
SELECT EVENT_ID, MACHINE_ID, EVENT_TYPE, STARTED_AT, ENDED_AT, NOTE FROM SPC_APP.DEV.FACT_EVENT
-- Add the rows of the next query below them.
UNION ALL
-- Take the factory's events.
SELECT EVENT_ID, MACHINE_ID, EVENT_TYPE, STARTED_AT, ENDED_AT, NOTE FROM SPC_APP.DEV.FACTORY_EVENT;

-- The control lot of a reading (the Levey-Jennings chart needs it): one new, empty-for-old-rows column.
-- Add the lot id column to the uploaded readings table if it is missing.
ALTER TABLE SPC_APP.DEV.UPLOADED_READINGS ADD COLUMN IF NOT EXISTS LOT_ID VARCHAR;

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
    -- Take the lot from the reading.
    s.LOT_ID                         AS LOT_ID,
    -- Leave the position in the subgroup empty.
    NULL::NUMBER                     AS SEQ_IN_SUBGROUP,
    -- Take the measured value.
    s.VALUE                          AS VALUE,
    -- Take the quality code.
    s.QUALITY                        AS QUALITY
-- Read from a combined list of readings.
FROM (
    -- First take the customer's readings, with no product or lot.
    SELECT MACHINE_ID, TAG, TS, VALUE, QUALITY, NULL::VARCHAR AS PRODUCT_ID, NULL::VARCHAR AS LOT_ID FROM SPC_APP.DEV.READINGS
    -- Add the rows of the next query below them.
    UNION ALL
    -- Take the uploaded readings, with their product and lot.
    SELECT MACHINE_ID, TAG, TS, VALUE, QUALITY, PRODUCT_ID, LOT_ID FROM SPC_APP.DEV.UPLOADED_READINGS
    -- Add the rows of the next query below them.
    UNION ALL
    -- Take the factory readings, with their product and no lot.
    SELECT MACHINE_ID, TAG, TS, VALUE, QUALITY, PRODUCT_ID, NULL::VARCHAR AS LOT_ID FROM SPC_APP.DEV.FACTORY_READINGS
-- Name the combined list s.
) s
-- Match each reading with its parameter, keeping readings that have none.
LEFT JOIN SPC_APP.DEV.DIM_PARAMETER p
       -- Match on both the machine and the tag.
       ON p.MACHINE_ID = s.MACHINE_ID AND p.TAG = s.TAG;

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
-- Read from a combined list of inspections.
FROM (
    -- First take the app's own inspections.
    SELECT MACHINE_ID, TAG, TS, SAMPLE_SIZE, DEFECTIVES, DEFECTS, OPPORTUNITIES FROM SPC_APP.DEV.INSPECTIONS
    -- Add the rows of the next query below them.
    UNION ALL
    -- Take the factory's inspections.
    SELECT MACHINE_ID, TAG, TS, SAMPLE_SIZE, DEFECTIVES, DEFECTS, OPPORTUNITIES FROM SPC_APP.DEV.FACTORY_INSPECTIONS
-- Name the combined list i.
) i
-- Match each inspection with its parameter, keeping inspections that have none.
LEFT JOIN SPC_APP.DEV.DIM_PARAMETER p
       -- Match on both the machine and the tag.
       ON p.MACHINE_ID = i.MACHINE_ID AND p.TAG = i.TAG;

-- The one new parameter: the readings and the inspections of the line share it (OP20 / LINE_STATUS).
-- Add the parameter OP20 LINE_STATUS to the parameter table.
INSERT INTO SPC_APP.DEV.DIM_PARAMETER (MACHINE_ID, TAG)
-- Do it only if that parameter does not exist yet.
SELECT 'OP20', 'LINE_STATUS' WHERE NOT EXISTS (SELECT 1 FROM SPC_APP.DEV.DIM_PARAMETER WHERE MACHINE_ID = 'OP20' AND TAG = 'LINE_STATUS');
