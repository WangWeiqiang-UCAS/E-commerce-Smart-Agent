package com.macro.mall.portal.service;

import com.macro.mall.model.OmsOrderItem;
import com.macro.mall.portal.domain.OmsOrderReturnApplyParam;

/**
 * 前台订单退货管理Service
 * Created by macro on 2018/10/17.
 */
public interface OmsPortalOrderReturnApplyService {
    /**
     * 校验会员、订单、商品行与可退数量
     */
    OmsOrderItem eligibleItem(OmsOrderReturnApplyParam request);

    int create(OmsOrderReturnApplyParam returnApply);

    /**
     * Creates a customer-owned after-sales application and returns its durable
     * commerce ID. Agent workflows use this ID as the event aggregate ID.
     */
    Long createAndReturnId(OmsOrderReturnApplyParam returnApply);
}
