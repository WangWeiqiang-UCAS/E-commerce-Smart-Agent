package com.macro.mall.portal.service.impl;

import com.macro.mall.common.exception.Asserts;
import com.macro.mall.model.OmsOrderItem;
import com.macro.mall.portal.domain.AgentRefundAction;
import com.macro.mall.portal.domain.OmsOrderReturnApplyParam;
import com.macro.mall.portal.service.AgentRefundActionService;
import com.macro.mall.portal.service.OmsPortalOrderReturnApplyService;
import com.macro.mall.portal.service.UmsMemberService;
import org.springframework.jdbc.core.JdbcTemplate;
import org.springframework.stereotype.Service;
import org.springframework.transaction.annotation.Transactional;
import org.springframework.transaction.annotation.Isolation;

import java.math.BigDecimal;
import java.nio.charset.StandardCharsets;
import java.security.MessageDigest;
import java.security.SecureRandom;
import java.time.Instant;
import java.time.temporal.ChronoUnit;
import java.util.Base64;
import java.util.List;
import java.util.Map;
import java.util.UUID;

@Service
public class AgentRefundActionServiceImpl implements AgentRefundActionService {
    private static final SecureRandom RANDOM = new SecureRandom();
    private final JdbcTemplate jdbcTemplate;
    private final UmsMemberService memberService;
    private final OmsPortalOrderReturnApplyService returnApplyService;

    public AgentRefundActionServiceImpl(JdbcTemplate jdbcTemplate, UmsMemberService memberService,
            OmsPortalOrderReturnApplyService returnApplyService) {
        this.jdbcTemplate = jdbcTemplate;
        this.memberService = memberService;
        this.returnApplyService = returnApplyService;
    }

    @Override
    public List<AgentRefundAction.Line> eligibleLines(Long orderId) {
        Long memberId = memberService.getCurrentMember().getId();
        return jdbcTemplate.query("""
                SELECT i.id, GREATEST(0, i.product_quantity - COALESCE((
                    SELECT SUM(a.product_count) FROM oms_order_return_apply a
                    WHERE a.order_id=i.order_id AND a.product_id=i.product_id
                      AND (a.order_item_id IS NULL OR a.order_item_id=i.id)
                      AND (a.status IS NULL OR a.status<>3)), 0)) AS remaining
                FROM oms_order_item i JOIN oms_order o ON o.id=i.order_id
                WHERE o.id=? AND o.member_id=? AND o.status IN (1,2,3)
                  AND o.delete_status=0 AND i.real_amount>0
                """, (rs, index) -> new AgentRefundAction.Line(rs.getLong("id"), rs.getInt("remaining")),
                orderId, memberId);
    }

    @Override
    public AgentRefundAction.ConfirmResponse result(String key, String threadId, String token) {
        var results = jdbcTemplate.query("""
                SELECT id, after_sale_id FROM oms_agent_action
                WHERE member_id=? AND action_type='REFUND' AND action_token_hash=?
                  AND idempotency_key=? AND status='CONSUMED'
                """, (rs, index) -> new AgentRefundAction.ConfirmResponse(
                    rs.getLong("id"), rs.getLong("after_sale_id"), "APPLICATION_CREATED"),
                memberService.getCurrentMember().getId(), sha256(threadId + ":" + token), key);
        return results.isEmpty() ? null : results.get(0);
    }

    @Override
    @Transactional
    public AgentRefundAction.PreviewResponse preview(AgentRefundAction.PreviewRequest request) {
        Long memberId = memberService.getCurrentMember().getId();
        OmsOrderReturnApplyParam selection = new OmsOrderReturnApplyParam();
        selection.setOrderId(request.orderId());
        selection.setProductId(request.productId());
        selection.setOrderItemId(request.orderItemId());
        selection.setProductCount(request.quantity());
        BigDecimal amount = amountFor(selection);
        Instant expiresAt = Instant.now().plus(10, ChronoUnit.MINUTES);
        String token = randomToken();
        Integer orderStatus = jdbcTemplate.queryForObject("SELECT status FROM oms_order WHERE id=? AND member_id=?", Integer.class, request.orderId(), memberId);
        String previewHash = sha256(memberId + ":" + request.orderId() + ":" + request.productId() + ":"
                + request.orderItemId() + ":" + request.quantity() + ":" + amount + ":" + request.reason());
        jdbcTemplate.update("INSERT INTO oms_agent_action (action_token_hash,member_id,action_type,order_id,order_item_id,product_id,quantity,reason,agent_trace_id,preview_hash,preview_amount,order_status_at_preview,status,created_at,expires_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,NOW(),DATE_ADD(NOW(), INTERVAL 10 MINUTE))",
                sha256(request.threadId() + ":" + token), memberId, "REFUND", request.orderId(), request.orderItemId(), request.productId(), request.quantity(),
                request.reason(), request.agentTraceId(), previewHash, amount, orderStatus, "PENDING");
        return new AgentRefundAction.PreviewResponse(token, previewHash, amount, expiresAt);
    }

    @Override
    @Transactional(isolation = Isolation.SERIALIZABLE)
    public AgentRefundAction.ConfirmResponse confirm(AgentRefundAction.ConfirmRequest request) {
        Long memberId = memberService.getCurrentMember().getId();
        List<Map<String, Object>> actions = jdbcTemplate.queryForList("SELECT *, expires_at > NOW() AS still_valid FROM oms_agent_action WHERE action_token_hash=? AND member_id=? AND action_type='REFUND' FOR UPDATE", sha256(request.threadId() + ":" + request.actionToken()), memberId);
        if (actions.isEmpty()) Asserts.fail("Refund preview not found");
        Map<String, Object> action = actions.get(0);
        if (!request.previewHash().equals(action.get("preview_hash"))
                || !request.agentTraceId().equals(action.get("agent_trace_id"))) Asserts.fail("Invalid refund confirmation");
        if ("CONSUMED".equals(action.get("status")) && request.idempotencyKey().equals(action.get("idempotency_key"))) {
            return new AgentRefundAction.ConfirmResponse(((Number) action.get("id")).longValue(),
                    ((Number) action.get("after_sale_id")).longValue(), "APPLICATION_CREATED");
        }
        if (!"PENDING".equals(action.get("status")) || action.get("order_item_id") == null
                || ((Number) action.get("still_valid")).intValue() != 1) {
            Asserts.fail("Refund preview has expired or was already used");
        }
        int claimed = jdbcTemplate.update("UPDATE oms_agent_action SET idempotency_key=?, confirmed_at=NOW() WHERE id=? AND idempotency_key IS NULL", request.idempotencyKey(), action.get("id"));
        if (claimed != 1) Asserts.fail("Refund confirmation is already in progress");
        OmsOrderReturnApplyParam apply = new OmsOrderReturnApplyParam();
        apply.setOrderId(((Number) action.get("order_id")).longValue());
        apply.setOrderItemId(((Number) action.get("order_item_id")).longValue());
        apply.setProductId(((Number) action.get("product_id")).longValue());
        apply.setProductCount(((Number) action.get("quantity")).intValue());
        apply.setReason((String) action.get("reason"));
        Integer orderStatus = jdbcTemplate.queryForObject("SELECT status FROM oms_order WHERE id=? AND member_id=? FOR UPDATE",
                Integer.class, apply.getOrderId(), memberId);
        if (orderStatus == null || !orderStatus.equals(action.get("order_status_at_preview"))) {
            Asserts.fail("Order changed. Request a new preview.");
        }
        if (amountFor(apply).compareTo((BigDecimal) action.get("preview_amount")) != 0) {
            Asserts.fail("Refund amount changed. Request a new preview.");
        }
        Long afterSaleId = returnApplyService.createAndReturnId(apply);
        jdbcTemplate.update("UPDATE oms_agent_action SET status='CONSUMED', after_sale_id=?, consumed_at=NOW() WHERE id=?", afterSaleId, action.get("id"));
        Long actionId = ((Number) action.get("id")).longValue();
        String eventId = UUID.randomUUID().toString();
        String payload = "{\"eventId\":\"" + eventId + "\",\"eventType\":\"after_sale.created\",\"schemaVersion\":1,\"aggregateId\":\""
                + afterSaleId + "\",\"traceId\":\"" + request.agentTraceId() + "\",\"occurredAt\":\"" + Instant.now() + "\"}";
        jdbcTemplate.update("INSERT INTO oms_outbox_event (event_id,event_type,schema_version,aggregate_id,trace_id,payload,occurred_at) VALUES (?,?,?,?,?,?,NOW())",
                eventId, "after_sale.created", 1, afterSaleId.toString(), request.agentTraceId(), payload);
        return new AgentRefundAction.ConfirmResponse(actionId, afterSaleId, "APPLICATION_CREATED");
    }

    private BigDecimal amountFor(OmsOrderReturnApplyParam selection) {
        OmsOrderItem item = returnApplyService.eligibleItem(selection);
        BigDecimal amount = item.getRealAmount()
                .multiply(BigDecimal.valueOf(selection.getProductCount()));
        if (amount.signum() <= 0) Asserts.fail("Invalid refund amount");
        return amount;
    }

    private String randomToken() { byte[] bytes = new byte[32]; RANDOM.nextBytes(bytes); return Base64.getUrlEncoder().withoutPadding().encodeToString(bytes); }
    private String sha256(String value) { try { byte[] hash = MessageDigest.getInstance("SHA-256").digest(value.getBytes(StandardCharsets.UTF_8)); StringBuilder result = new StringBuilder(); for (byte b : hash) result.append(String.format("%02x", b)); return result.toString(); } catch (Exception e) { throw new IllegalStateException(e); } }
}
