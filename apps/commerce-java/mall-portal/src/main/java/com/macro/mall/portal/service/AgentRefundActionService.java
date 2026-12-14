package com.macro.mall.portal.service;

import com.macro.mall.portal.domain.AgentRefundAction;

public interface AgentRefundActionService {
    java.util.List<AgentRefundAction.Line> eligibleLines(Long orderId);

    AgentRefundAction.ConfirmResponse result(String idempotencyKey, String threadId, String actionToken);

    AgentRefundAction.PreviewResponse preview(AgentRefundAction.PreviewRequest request);

    AgentRefundAction.ConfirmResponse confirm(AgentRefundAction.ConfirmRequest request);
}
