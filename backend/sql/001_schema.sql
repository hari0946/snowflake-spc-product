-- Creates ONLY new objects. Nothing here alters or drops anything that already exists.
-- Create the SPC_APP database if it does not exist yet.
CREATE DATABASE IF NOT EXISTS SPC_APP;
-- Create the CORE schema inside it if it does not exist yet.
CREATE SCHEMA IF NOT EXISTS SPC_APP.CORE;

-- Create the table of raw readings if it does not exist yet.
CREATE TABLE IF NOT EXISTS SPC_APP.CORE.READINGS (
    -- A number that the database fills in by itself to identify each reading.
    READING_ID   NUMBER AUTOINCREMENT PRIMARY KEY,
    -- The id of the sensor, which is required.
    SENSOR_ID    VARCHAR(128)  NOT NULL,
    -- The time of the measurement, which is required.
    MEASURED_AT  TIMESTAMP_NTZ NOT NULL,
    -- The measured value, which is required.
    VALUE        FLOAT         NOT NULL,
    -- The subgroup the reading belongs to, if any.
    SUBGROUP_ID  VARCHAR(128),
    -- The time the reading was loaded, which is filled in automatically.
    INGESTED_AT  TIMESTAMP_NTZ NOT NULL DEFAULT CURRENT_TIMESTAMP()
);
