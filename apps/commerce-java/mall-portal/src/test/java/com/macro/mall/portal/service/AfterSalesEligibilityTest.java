package com.macro.mall.portal.service;

import com.macro.mall.common.exception.ApiException;
import com.macro.mall.mapper.OmsOrderItemMapper;
import com.macro.mall.mapper.OmsOrderMapper;
import com.macro.mall.mapper.OmsOrderReturnApplyMapper;
import com.macro.mall.model.OmsOrder;
import com.macro.mall.model.OmsOrderItem;
import com.macro.mall.model.OmsOrderReturnApply;
import com.macro.mall.model.UmsMember;
import com.macro.mall.portal.domain.OmsOrderReturnApplyParam;
import com.macro.mall.portal.service.impl.OmsPortalOrderReturnApplyServiceImpl;
import org.junit.jupiter.api.Test;
import org.springframework.test.util.ReflectionTestUtils;

import java.util.List;
import java.util.HashMap;
import java.util.Map;
import java.math.BigDecimal;
import java.time.Instant;
import com.macro.mall.portal.domain.AgentRefundAction;
import com.macro.mall.portal.service.impl.AgentRefundActionServiceImpl;
import org.springframework.jdbc.core.JdbcTemplate;
import static org.mockito.ArgumentMatchers.anyString;
import static org.mockito.ArgumentMatchers.eq;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.mockito.Mockito.verify;
import static org.mockito.Mockito.never;

import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.mockito.ArgumentMatchers.any;
import static org.mockito.Mockito.mock;
import static org.mockito.Mockito.when;

class AfterSalesEligibilityTest {
    @Test
    void rejectsAfterSalesForAnUnpaidOrder() {
        OmsOrder order = order(0);
        OmsPortalOrderReturnApplyServiceImpl service = serviceFor(order);

        assertThrows(ApiException.class, () -> service.createAndReturnId(request(1)));
    }

    @Test
    void rejectsQuantityAlreadyCoveredByOpenAfterSales() {
        OmsOrder order = order(1);
        OmsOrderItem item = new OmsOrderItem();
        item.setProductQuantity(2);
        OmsOrderReturnApply existing = new OmsOrderReturnApply();
        existing.setProductCount(2);
        existing.setStatus(0);

        OmsPortalOrderReturnApplyServiceImpl service = serviceFor(order);
        OmsOrderItemMapper itemMapper = mock(OmsOrderItemMapper.class);
        OmsOrderReturnApplyMapper returnMapper = mock(OmsOrderReturnApplyMapper.class);
        when(itemMapper.selectByExample(any())).thenReturn(List.of(item));
        when(returnMapper.selectByExample(any())).thenReturn(List.of(existing));
        ReflectionTestUtils.setField(service, "orderItemMapper", itemMapper);
        ReflectionTestUtils.setField(service, "returnApplyMapper", returnMapper);

        assertThrows(ApiException.class, () -> service.createAndReturnId(request(1)));
    }

    @Test
    void partialReturnUsesSelectedLineAndUnitPaidPrice() {
        var service = serviceFor(order(1));
        var itemMapper = mock(OmsOrderItemMapper.class);
        var returnMapper = mock(OmsOrderReturnApplyMapper.class);
        ReflectionTestUtils.setField(service, "orderItemMapper", itemMapper);
        ReflectionTestUtils.setField(service, "returnApplyMapper", returnMapper);
        var second = new OmsOrderItem();
        second.setId(22L);
        second.setProductQuantity(3);
        second.setRealAmount(new java.math.BigDecimal("2022.81"));
        var firstReturn = new OmsOrderReturnApply();
        firstReturn.setOrderItemId(21L);
        firstReturn.setProductCount(3);
        firstReturn.setStatus(1);
        when(itemMapper.selectByExample(any())).thenReturn(List.of(second));
        when(returnMapper.selectByExample(any())).thenReturn(List.of(firstReturn));
        var request = request(1);
        request.setOrderItemId(22L);
        service.createAndReturnId(request);
        var saved = org.mockito.ArgumentCaptor.forClass(OmsOrderReturnApply.class);
        org.mockito.Mockito.verify(returnMapper).insert(saved.capture());
        org.junit.jupiter.api.Assertions.assertEquals(22L, saved.getValue().getOrderItemId());
        org.junit.jupiter.api.Assertions.assertEquals(new java.math.BigDecimal("2022.81"), saved.getValue().getReturnAmount());
    }

    @Test
    void confirmationRechecksExpiryStateAmountAndReplaysOnlyTheOriginalKey() {
        var jdbc = mock(JdbcTemplate.class);
        var member = new UmsMember();
        member.setId(9L);
        var members = mock(UmsMemberService.class);
        when(members.getCurrentMember()).thenReturn(member);
        var returns = mock(OmsPortalOrderReturnApplyService.class);
        var service = new AgentRefundActionServiceImpl(jdbc, members, returns);
        var item = new OmsOrderItem();
        item.setRealAmount(new BigDecimal("100.00"));
        var action = new HashMap<String, Object>(Map.of(
                "id", 6L, "order_id", 1L, "order_item_id", 22L, "product_id", 2L, "quantity", 1,
                "preview_hash", "hash", "agent_trace_id", "trace", "status", "PENDING", "still_valid", 0));
        action.put("order_status_at_preview", 1);
        action.put("preview_amount", new BigDecimal("99.00"));
        when(jdbc.queryForList(anyString(), anyString(), eq(9L))).thenReturn(List.of(action));
        when(jdbc.update(anyString(), eq("key"), eq(6L))).thenReturn(1);
        when(jdbc.queryForObject(anyString(), eq(Integer.class), eq(1L), eq(9L))).thenReturn(2, 1);
        when(returns.eligibleItem(any())).thenReturn(item);
        when(returns.createAndReturnId(any())).thenReturn(55L);
        var request = new AgentRefundAction.ConfirmRequest("thread", "token", "key", "hash", "trace", Instant.now());
        assertThrows(ApiException.class, () -> service.confirm(request));
        action.put("still_valid", 1);
        assertThrows(ApiException.class, () -> service.confirm(request));
        assertThrows(ApiException.class, () -> service.confirm(request));
        verify(returns, never()).createAndReturnId(any());
        action.put("preview_amount", new BigDecimal("100.00"));
        var result = service.confirm(request);
        action.put("status", "CONSUMED");
        action.put("after_sale_id", 55L);
        action.put("idempotency_key", "key");
        assertEquals(result, service.confirm(request));
        action.put("idempotency_key", "different");
        assertThrows(ApiException.class, () -> service.confirm(request));
        verify(returns).createAndReturnId(any());
    }

    private OmsPortalOrderReturnApplyServiceImpl serviceFor(OmsOrder order) {
        OmsOrderMapper orderMapper = mock(OmsOrderMapper.class);
        UmsMemberService memberService = mock(UmsMemberService.class);
        UmsMember member = new UmsMember();
        member.setId(9L);
        when(orderMapper.selectByPrimaryKey(1L)).thenReturn(order);
        when(memberService.getCurrentMember()).thenReturn(member);
        OmsPortalOrderReturnApplyServiceImpl service = new OmsPortalOrderReturnApplyServiceImpl();
        ReflectionTestUtils.setField(service, "orderMapper", orderMapper);
        ReflectionTestUtils.setField(service, "memberService", memberService);
        return service;
    }

    private OmsOrder order(int status) {
        OmsOrder order = new OmsOrder();
        order.setId(1L);
        order.setMemberId(9L);
        order.setStatus(status);
        return order;
    }

    private OmsOrderReturnApplyParam request(int quantity) {
        OmsOrderReturnApplyParam request = new OmsOrderReturnApplyParam();
        request.setOrderId(1L);
        request.setProductId(2L);
        request.setProductCount(quantity);
        return request;
    }
}
