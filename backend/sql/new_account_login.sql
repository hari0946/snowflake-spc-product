-- Login for the app: two new tables in SPC_APP.DEV. NOT RUN: waits for approval.
-- Creates new objects only. Changes no existing table and loads no data.
USE ROLE SPC_ADMIN;
USE SECONDARY ROLES NONE;
USE WAREHOUSE COMPUTE_WH;
USE DATABASE SPC_APP;
USE SCHEMA DEV;

-- One row per account. The password itself is never stored, only a salted one-way hash.
CREATE TABLE IF NOT EXISTS SPC_APP.DEV.APP_USER (
    EMAIL          VARCHAR       NOT NULL,
    FULL_NAME      VARCHAR       NOT NULL,
    PASSWORD_HASH  VARCHAR       NOT NULL,
    CREATED_AT     TIMESTAMP_NTZ NOT NULL
);

-- One row per login that is still open. Only a hash of the browser's login token is stored.
CREATE TABLE IF NOT EXISTS SPC_APP.DEV.APP_SESSION (
    TOKEN_HASH  VARCHAR       NOT NULL,
    EMAIL       VARCHAR       NOT NULL,
    CREATED_AT  TIMESTAMP_NTZ NOT NULL,
    EXPIRES_AT  TIMESTAMP_NTZ NOT NULL
);
