-- NOT RUN. For approval: what ONE press of "Save to database" in the Save limits window does on SPC_APP.DEV.
-- The application runs these with bound values (%(name)s); nothing here is meant to be run by hand.
-- The values are the ones shown in the window under "Will be stored" (an empty box keeps the value stored now).

-- Start a transaction, so that all the next changes happen together or not at all.
BEGIN;

-- Must change exactly 1 row. Otherwise the application rolls back and nothing is saved.
-- Update the parameter table.
UPDATE SPC_APP.DEV.DIM_PARAMETER
   -- Set the lower limit, upper limit and target to the values bound by the app.
   SET LSL = %(lsl)s, USL = %(usl)s, TARGET = %(target)s
 -- Change only the parameter with the given id.
 WHERE PARAM_ID = %(param_id)s;

-- Finish the transaction and keep the change.
COMMIT;

-- Then, in its own transaction, one audit row (ACTION 'SPEC_CHANGE', ENTITY_TYPE 'PARAMETER', ENTITY_ID = the parameter's ID).
-- ACTOR = the name typed in the window, ACTOR_ROLE = 'quality_engineer' (as declared; it cannot be checked until sign-in exists).
-- DETAILS holds the old values, the new values and the reason, so the old limits can be put back.
-- Start a second transaction for the audit row.
BEGIN;
-- Add one row to the audit log with the time, the person, the role, the action and the item.
INSERT INTO SPC_APP.DEV.AUDIT_LOG (EVENT_AT, ACTOR, ACTOR_ROLE, ACTION, ENTITY_TYPE, ENTITY_ID, DETAILS, QUERY_ID)
-- Take the values from the bound values, and read the details as JSON.
SELECT %(event_at)s, %(actor)s, %(role)s, %(action)s, %(entity_type)s, %(entity_id)s, PARSE_JSON(%(details)s), %(query_id)s;
-- Finish the transaction and keep the audit row.
COMMIT;

-- If the audit insert failed after the update was committed, the limits stay changed without an audit row. The page then says
-- "We do not know whether the limits were saved" and tells the person to check the stored values.
