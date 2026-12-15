-- Login for the app: two new tables in SPC_APP.DEV. NOT RUN: waits for approval.
-- Creates new objects only. Changes no existing table and loads no data.
-- Use the SPC_ADMIN role for everything below.
USE ROLE SPC_ADMIN;
-- Do not use any secondary roles, so only that role counts.
USE SECONDARY ROLES NONE;
-- Use the COMPUTE_WH warehouse to run queries.
USE WAREHOUSE COMPUTE_WH;
-- Use the SPC_APP database.
USE DATABASE SPC_APP;
-- Use the DEV schema.
USE SCHEMA DEV;

-- One row per account. The password itself is never stored, only a salted one-way hash.
-- Create the table of user accounts if it is missing.
CREATE TABLE IF NOT EXISTS SPC_APP.DEV.APP_USER (
    -- The email address of the user, which is required.
    EMAIL          VARCHAR       NOT NULL,
    -- The full name of the user, which is required.
    FULL_NAME      VARCHAR       NOT NULL,
    -- The salted one-way hash of the password, which is required.
    PASSWORD_HASH  VARCHAR       NOT NULL,
    -- The time the account was created, which is required.
    CREATED_AT     TIMESTAMP_NTZ NOT NULL
);

-- One row per login that is still open. Only a hash of the browser's login token is stored.
-- Create the table of open logins if it is missing.
CREATE TABLE IF NOT EXISTS SPC_APP.DEV.APP_SESSION (
    -- The hash of the login token, which is required.
    TOKEN_HASH  VARCHAR       NOT NULL,
    -- The email address of the user who logged in, which is required.
    EMAIL       VARCHAR       NOT NULL,
    -- The time the login started, which is required.
    CREATED_AT  TIMESTAMP_NTZ NOT NULL,
    -- The time the login stops working, which is required.
    EXPIRES_AT  TIMESTAMP_NTZ NOT NULL
);
