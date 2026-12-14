"""Public presentation for the customer channel. Raw provenance stays in graph state."""
import json
import re
from decimal import Decimal, InvalidOperation

from app.graph.order_reply import STATUS_LABELS


def public_text(value: str, *, assistant: bool = True) -> str:
    if assistant:
        value = re.split(r"(?im)^[ \t]*Sources:[ \t]*$", value, maxsplit=1)[0]
        value = re.sub(r"(?is)\[(?:tool\s+name|citation\s+source)=[^\]]*(?:\]|$)", "", value)
        value = re.sub(r"(?m)^#{1,6}\s+", "", value)
        value = re.sub(r"\*\*(.+?)\*\*", r"\1", value)
        value = re.sub(r"(?m)^[-*]\s+", "• ", value)
    return re.sub(r"\[(?:ID|PAYMENT|PHONE|EMAIL|ADDRESS)_REDACTED\]", "（已隐藏敏感信息）", value).strip()


def public_content(content: dict, sender: str) -> dict:
    # Never send private tool provenance or workflow keys to the customer.
    from app.core.config import settings
    result = {k: content[k] for k in ("card", "public_sources") if k in content}
    if not settings.SUPPORT_CARDS_ENABLED:
        result.pop("card", None)
    if content.get("event") in {"human_takeover", "returned_to_agent", "human_transfer"}:
        result["message"] = {"human_takeover": "人工客服已接入，请继续说明您的问题。",
                             "returned_to_agent": "人工接待已结束，您可以继续咨询智能客服。",
                             "human_transfer": "已转交其他坐席。"}[content["event"]]
        return result
    if content.get("interrupt"):
        result["interrupt"] = True
    if content.get("message"):
        result["message"] = public_text(content["message"], assistant=sender == "agent")
    return result


def labels(raw: object) -> list[str]:
    try:
        pairs = json.loads(raw) if isinstance(raw, str) else raw
        if isinstance(pairs, list):
            return [p["value"].strip() for p in pairs if isinstance(p, dict)
                    and isinstance(p.get("value"), str)
                    and re.fullmatch(r"[\w +./-]{1,32}", p["value"])]
    except ValueError:
        pass
    return []


def normalized(text: str) -> str:
    return re.sub(r"\s+", "", text.lower()).replace("gb", "g")


def product_reply(detail: dict, question: str, selected: int | None) -> tuple[str, dict | None]:
    skus = detail["skus"]
    name = detail["product"].get("name") or "当前商品"
    q = normalized(question)
    options = {normalized(v) for sku in skus for v in sku.get("spec", [])}
    matches = {v for v in options if v and v in q}
    matches = {v for v in matches if not any(v in longer and v != longer for longer in matches)}
    candidates = skus
    if matches:
        candidates = [s for s in skus if matches <= {normalized(v) for v in s.get("spec", [])}]
    elif selected is not None and "哪些规格" not in q:
        candidates = [s for s in skus if s["id"] == selected]
    if any(token not in options for token in re.findall(r"\d+(?:g|tb)|[红橙黄绿青蓝紫黑白灰金银粉]色", q)):
        candidates = []
    if not candidates:
        return "暂时无法确认这个规格的价格和库存，请重新选择商品规格。", None
    if len(candidates) != 1 or "哪些规格" in q:
        variants = [" / ".join(s.get("spec", [])) for s in candidates]
        return "请选择具体规格后查询价格和库存。" + "\n".join([""] + [v for v in variants if v][:10]), None
    sku, = candidates
    spec = " / ".join(sku.get("spec", [])) or "当前规格"
    price = sku.get("promotionPrice")
    if price is None:
        price = sku.get("price")
    try:
        amount = Decimal(str(price))
        if not amount.is_finite() or amount < 0:
            raise InvalidOperation
        price_text = f"页面标价 ¥{amount:,.2f}"
    except InvalidOperation:
        price_text = "暂时无法确认价格"
    stock = sku.get("stock")
    stock_text = "暂时无法确认库存"
    if type(stock) is int and stock >= 0:
        stock_text = f"可售 {stock} 件" if stock else "该规格暂时售罄"
    body = f"{spec}\n{price_text} · {stock_text}"
    return f"{name}\n{body}", {"version": 1, "kind": "product", "title": name, "detail": body}


def customer_message(state: dict) -> dict:
    result = {"message": public_text(state["answer"])}
    if state.get("product_card"):
        result["card"] = state["product_card"]
    order = state.get("order_data")
    if order and state.get("intent") == "ORDER":
        status = str(order.get("status"))
        card = {"version": 1, "kind": "order", "orderId": order.get("id"),
                "title": STATUS_LABELS.get(status, "订单状态待确认"),
                "detail": result["message"].replace(" · " + STATUS_LABELS.get(status, "订单状态待确认"), "", 1), "actions": ["view_order"]}
        card["statusText"] = card["title"]
        card["items"] = [{"name": item["productName"], "quantity": item["productQuantity"]}
                         for item in order.get("orderItemList") or []
                         if item.get("productName") and type(item.get("productQuantity")) is int]
        try:
            amount = Decimal(str(order.get("payAmount"))) * 100
            if amount.is_finite() and 0 <= amount <= 2**53 - 1 and amount == amount.to_integral_value():
                card.update(amountMinor=int(amount), currency="CNY")
        except InvalidOperation:
            pass
        if order.get("orderSn"):
            card["orderLabel"] = "尾号 " + str(order["orderSn"])[-4:]
        if status in ("1", "2", "3"):
            card["actions"].append("order_service")
        result["card"] = card
    sources = []
    for chunk in state.get("context") or []:
        match = re.search(r"\[citation source=([\w .\u4e00-\u9fff-]{1,80}); version=([\w.-]{1,30});", chunk)
        if match and match.group() in state["answer"]:
            sources.append(f"{match[1]}（{match[2]}）")
    if sources:
        result["public_sources"] = list(dict.fromkeys(sources))
    return result
