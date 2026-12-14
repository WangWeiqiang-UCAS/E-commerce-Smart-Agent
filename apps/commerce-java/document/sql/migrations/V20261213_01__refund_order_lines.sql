-- Existing applications without a line ID count against every matching line.
ALTER TABLE oms_agent_action ADD COLUMN order_item_id BIGINT NULL AFTER order_id;
ALTER TABLE oms_order_return_apply ADD COLUMN order_item_id BIGINT NULL AFTER order_id;
