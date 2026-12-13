"""Customer-facing wording for the member-scoped commerce order response."""
import hashlib
import re
from decimal import Decimal, InvalidOperation


STATUS_LABELS = {"0": "等待付款", "1": "等待发货", "2": "等待收货", "3": "交易完成", "4": "交易关闭", "5": "无效订单"}


def reference_digest(reference: str) -> str:
    return hashlib.sha256(reference.upper().encode()).hexdigest()


def requested_reference(question: str) -> str | None:
    # Only a digest reaches graph state. Compare against the member's own orders.
    match = re.search(r"(?<![A-Za-z0-9])(?:SN\d+|\d{16,24})(?![A-Za-z0-9])", question, re.I)
    return reference_digest(match.group()) if match else None


def order_summary(order: dict, *, compact: bool = False) -> str:
    number = order.get("orderSn") or "暂无单号"
    status = STATUS_LABELS.get(str(order.get("status")), "状态待确认")
    lines = [f"订单 {number} · {status}"]
    items = []
    for item in order.get("orderItemList") or []:
        if name := item.get("productName"):
            quantity = item.get("productQuantity")
            items.append(f"{name} × {quantity}" if quantity is not None else name)
    if items:
        lines.append(f"{items[0]} 等 {len(items)} 项商品" if compact and len(items) > 1 else "、".join(items))
    try:
        amount = Decimal(str(order.get("payAmount")))
        if amount.is_finite():
            lines.append(f"订单金额 ¥{amount:,.2f}")
    except InvalidOperation:
        pass
    return "\n".join(lines)


def order_detail_reply(order: dict, logistics: dict | None, tracking_requested: bool) -> str:
    lines = [order_summary(order)]
    shipment = logistics or {}
    tracking = shipment.get("deliverySn") or order.get("deliverySn")
    if tracking:
        carrier = shipment.get("deliveryCompany")
        lines.append(f"物流单号 {tracking}" + (f"（{carrier}）" if carrier else ""))
    elif str(order.get("status")) == "1":
        lines.append("商品正在等待发货，暂无物流单号。")
    elif tracking_requested:
        lines.append("暂未查到物流单号。")
    for key, label in (("deliveryTime", "发货时间"), ("receiveTime", "收货时间")):
        if shipment.get(key):
            lines.append(f"{label} {shipment[key]}")
    return "\n".join(lines)
