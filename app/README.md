# SPC for OT sensor data

Statistical process control (control charts, limits, rule signals, chart advisor) on your own
sensor data, running entirely in your Snowflake account.

## Setup
1. Install the app. Approve the privileges it requests (create a compute pool, bind a service endpoint).
2. Optionally bind the `READINGS` and `INSPECTIONS` references to your tables. Readings can also be uploaded as CSV (`POST /api/v1/readings/csv`).
3. Give the app a warehouse: `GRANT USAGE ON WAREHOUSE <wh> TO APPLICATION <app>;`
4. Start it: `CALL <app>.core.start_app('<wh>');`
5. Open the endpoint of service `core.spc_service` (`SHOW ENDPOINTS IN SERVICE core.spc_service`).
