"use client";

import { FormEvent, useCallback, useEffect, useRef, useState } from "react";

export type RefundSelection = { orderItemId: number; orderId: number; productId: number; quantity: number };
export type OrderCancellationSelection = { orderId: number; orderSn?: string };
export type StorefrontContext =
  | { kind: "general" }
  | { kind: "product"; productId: number; skuId?: number; specLabel?: string; productName?: string }
  | { kind: "order"; orderId: number; orderSn?: string; items: { orderItemId?: number; spec?: string; productId: number; productName: string; quantity: number }[] };
type Preview = { actionToken: string; previewHash: string; amount: number; expiresAt: string };
type CancellationPreview = { actionToken: string; previewHash: string; expiresAt: string };
type ConfirmedAfterSale = { actionId: number; afterSaleId: number; status: "APPLICATION_CREATED" };
type Product = { id: number; name: string; price: number; promotionPrice?: number; stock: number; brandName?: string; description?: string };
type Sku = { id: number; skuCode: string; price: number; promotionPrice?: number; stock: number | null; attributes?: string };
function specLabel(sku: Sku) {
  try {
    const pairs = JSON.parse(sku.attributes || "[]") as { value: string }[];
    return pairs.map(pair => pair.value).join(" / ") || "商品规格";
  } catch { return "商品规格"; }
}
type ProductDetail = { product: Product; skus: Sku[] };
type InterruptPayload = {
  kind: "refund_preview_confirmation";
  thread_id?: string;
  order_sn?: string;
  draft: { orderItemId?: number; orderId: number; orderSn: string; productId: number; productName: string; quantity: number; reason: string };
};
type HistoryMessage = {
  id: number;
  message_type: string;
  sender_type: string;
  content: { card?: {version: number; kind: string; title: string; detail: string; orderId?: number; actions?: string[]}; public_sources?: string[]; message?: string; handoff?: unknown; interrupt?: unknown };
  created_at: string;
};
type HandoffStatus = { followups?: boolean; availability?: "offline" | "online" | "unknown"; mode: "agent" | "pending_human" | "human"; expires_at?: string };

export function CustomerSupportWidget({ threadId, context }: {
  threadId: string; context: StorefrontContext
}) {
  const [question, setQuestion] = useState("");
  const [view, setView] = useState<"chat" | "products" | "orders">("chat");
  const [searched, setSearched] = useState(false);
  const [searching, setSearching] = useState(false);
  const [requestingHuman, setRequestingHuman] = useState(false);
  const input = useRef<HTMLInputElement>(null);
  const transcript = useRef<HTMLDivElement>(null);
  const followLatest = useRef(true);
  const sending = useRef(false);
  const [productQuery, setProductQuery] = useState("");
  const [products, setProducts] = useState<Product[]>([]);
  const [selectedProduct, setSelectedProduct] = useState<ProductDetail | null>(null);
  const [loadingProductId, setLoadingProductId] = useState<number | null>(null);
  const [history, setHistory] = useState<HistoryMessage[]>([]);
  const [handoff, setHandoff] = useState<HandoffStatus>({ mode: "agent" });
  const handoffMode = handoff.mode;
  const disabledFollowup = handoffMode !== "agent" && handoff.followups === false;
  const [now, setNow] = useState(Date.now);
  const statusVersion = useRef(0);
  const updatingHandoff = useRef(false);
  const secondsLeft = handoff.expires_at ? Math.max(0, Math.ceil((Date.parse(handoff.expires_at) - now) / 1000)) : 0;
  const [streaming, setStreaming] = useState(false);
  const [pendingInterrupt, setPendingInterrupt] = useState<InterruptPayload | null>(null);
  const lines = context.kind === "order" ? context.items : [];
  const only = lines.length === 1 && lines[0].quantity === 1 ? lines[0] : undefined;
  const [lineId, setLineId] = useState(only?.orderItemId);
  const [count, setCount] = useState(only ? "1" : "");
  const line = lines.find(item => item.orderItemId && item.orderItemId === lineId);
  const [afterSaleRefresh, refreshAfterSale] = useState(0);
  const [remaining, setRemaining] = useState<Record<number, number> | null>(null);
  const orderId = context.kind === "order" ? context.orderId : undefined;
  useEffect(() => {
    if (!orderId || view !== "orders") return;
    const controller = new AbortController();
    setRemaining(null);
    fetch(`/api/orders/${orderId}/refund-lines`, {cache: "no-store", signal: controller.signal})
      .then(response => response.json())
      .then(body => {
        if (!Array.isArray(body?.data)) throw new Error();
        if (!controller.signal.aborted) setRemaining(Object.fromEntries(
          body.data.map((entry: {orderItemId: number; remaining: number}) => [entry.orderItemId, entry.remaining])
        ));
      }).catch(() => { if (!controller.signal.aborted) setError("可退数量查询失败，请返回后重试。"); });
    return () => controller.abort();
  }, [view, orderId, afterSaleRefresh]);
  const available = lineId ? remaining?.[lineId] ?? 0 : 0;
  const canPreview = line && Number(count) <= available && Number.isInteger(Number(count)) && Number(count) >= 1 && Number(count) <= line.quantity;
  const [refundBusy, setRefundBusy] = useState(false);
  const refundLock = useRef(false);
  const [reason, setReason] = useState("");
  const [preview, setPreview] = useState<Preview | null>(null);
  const [refundIdempotencyKey, setRefundIdempotencyKey] = useState<string | null>(null);
  const [cancellationPreview, setCancellationPreview] = useState<CancellationPreview | null>(null);
  const [cancellationTraceId, setCancellationTraceId] = useState<string | null>(null);
  const [cancellationIdempotencyKey, setCancellationIdempotencyKey] = useState<string | null>(null);
  const [agentTraceId, setAgentTraceId] = useState<string | null>(null);
  const [afterSaleIdForEvidence, setAfterSaleIdForEvidence] = useState<number | null>(null);
  const [evidenceFiles, setEvidenceFiles] = useState<File[]>([]);
  const [evidenceObjectKeys, setEvidenceObjectKeys] = useState<string[]>([]);
  const [uploadingEvidence, setUploadingEvidence] = useState(false);
  const [error, setError] = useState("");
  const historyVersion = useRef(0);

  const loadHistory = useCallback(async () => {
    const version = ++historyVersion.current;
    const response = await fetch(`/api/chat/history/${encodeURIComponent(threadId)}`, { cache: "no-store" });
    if (!response.ok) return;
    const messages = await response.json() as HistoryMessage[];
    if (!sending.current && version === historyVersion.current) {
      setHistory([...new Map(messages.map(m => [m.id, m])).values()]);
    }
  }, [threadId]);

  const loadHandoffStatus = useCallback(async () => {
    if (updatingHandoff.current) return;
    const version = ++statusVersion.current;
    const response = await fetch(`/api/chat/handoff-status/${encodeURIComponent(threadId)}`, { cache: "no-store" });
    if (!response.ok) return;
    const status = await response.json() as HandoffStatus;
    if (version === statusVersion.current) {
      setNow(Date.now());
      setHandoff(status);
    }
  }, [threadId]);

  useEffect(() => {
    void loadHistory();
    void loadHandoffStatus();
    const interval = window.setInterval(() => { void loadHistory(); void loadHandoffStatus(); }, 10_000);
    return () => window.clearInterval(interval);
  }, [loadHistory, loadHandoffStatus]);

  useEffect(() => {
    if (handoffMode !== "pending_human" || !handoff.expires_at) return;
    const ticker = window.setInterval(() => setNow(Date.now()), 1000);
    const timeout = window.setTimeout(() => {
      void loadHandoffStatus().then(loadHistory);
    }, Math.max(0, Date.parse(handoff.expires_at) - Date.now()) + 100);
    return () => { window.clearInterval(ticker); window.clearTimeout(timeout); };
  }, [handoffMode, handoff.expires_at, loadHandoffStatus, loadHistory]);

  useEffect(() => {
    if (view === "chat" && followLatest.current && transcript.current) {
      transcript.current.scrollTop = transcript.current.scrollHeight;
    }
  }, [history, pendingInterrupt, view]);

  async function ask(event: FormEvent) {
    event.preventDefault();
    if (!question.trim() || streaming || sending.current) return;
    if (handoffMode !== "agent") {
      sending.current = true;
      setStreaming(true);
      setError("");
      try {
        const response = await fetch("/api/chat/human-message", {
          method: "POST", headers: {"Content-Type": "application/json"},
          body: JSON.stringify({thread_id: threadId, message: question, expires_at: handoff.expires_at})
        });
        if (response.ok) setQuestion("");
        else setError(response.status === 409 ? "接待状态已变化，请核对后重新发送。" : "未发送，请稍后再试。");
      } catch { setError("连接中断，请先检查聊天记录。"); }
      finally {
        sending.current = false;
        setStreaming(false);
        await Promise.all([loadHistory(), loadHandoffStatus()]);
      }
      return;
    }
    setError("");
    sending.current = true;
    followLatest.current = true;
    setStreaming(true);
    setPendingInterrupt(null);
    setHistory(previous => [...previous, {
      id: Date.now(), message_type: "text", sender_type: "user",
      content: { message: question }, created_at: new Date().toISOString()
    }]);
    setQuestion("");

    try {
      const response = await fetch("/api/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          question, thread_id: threadId,
          context: context.kind === "product" ? { kind: "product", product_id: context.productId, sku_id: context.skuId }
            : context.kind === "order" ? { kind: "order", order_id: context.orderId } : undefined
        })
      });
      if (!response.ok || !response.body) {
        setError(response.status === 409 ? "此会话已转交人工客服。" : "消息发送失败，请重试。");
        setQuestion(question);
        return;
      }

      let assistant = "";
      const replyId = -Date.now();
      const reader = response.body.getReader();
      const decoder = new TextDecoder();
      let buffer = "";
      for (;;) {
        const result = await reader.read();
        if (result.done) break;
        buffer += decoder.decode(result.value, { stream: true });
        const events = buffer.split("\n\n");
        buffer = events.pop() ?? "";
        for (const eventText of events) {
          const line = eventText.split("\n").find(value => value.startsWith("data: "));
          if (!line) continue;
          const data = line.slice(6);
          if (data === "[DONE]") continue;
          try {
            const payload = JSON.parse(data);
            if (payload.token) {
              assistant += payload.token;
              const reply = { id: replyId, message_type: "text", sender_type: "agent", content: { message: assistant, card: payload.card, public_sources: payload.public_sources }, created_at: new Date().toISOString() };
              setHistory(previous => previous.at(-1)?.id === replyId ? [...previous.slice(0, -1), reply] : [...previous, reply]);
            } else if (payload.interrupt) {
              setPendingInterrupt(payload.interrupt as InterruptPayload);
            } else if (payload.error) {
              setError("客服暂时无法回复，请稍后再试。");
            }
          } catch { /* ignore malformed stream event */ }
        }
      }
    } catch {
      setError("连接已中断，请稍后重试。");
      setQuestion(question);
    } finally {
      sending.current = false;
      setStreaming(false);
      void loadHistory();
    }
  }

  async function searchProducts(event: FormEvent) {
    event.preventDefault();
    if (!productQuery.trim() || searching) return;
    setError("");
    setSelectedProduct(null);
    setSearching(true);
    setSearched(false);
    setProducts([]);
    try {
      const response = await fetch(`/api/products/search?${new URLSearchParams({ query: productQuery.trim() })}`, { cache: "no-store" });
      const body: { data?: Product[] } | null = await response.json().catch(() => null);
      if (!response.ok || !Array.isArray(body?.data)) return setError("暂时无法搜索商品，请重试。");
      setProducts(body.data);
      setSearched(true);
    } catch {
      setError("暂时无法搜索商品，请重试。");
    } finally {
      setSearching(false);
    }
  }

  async function showProductDetail(productId: number) {
    if (loadingProductId !== null) return;
    setError("");
    setLoadingProductId(productId);
    try {
      const response = await fetch(`/api/products/${encodeURIComponent(String(productId))}`, { cache: "no-store" });
      const body: { data?: ProductDetail } | null = await response.json().catch(() => null);
      if (!response.ok || !body?.data || !Array.isArray(body.data.skus)) {
        setError("暂时无法读取商品规格。");
        return;
      }
      setSelectedProduct(body.data);
    } finally {
      setLoadingProductId(null);
    }
  }

  async function decide(decision: "confirmed" | "cancelled") {
    if (!pendingInterrupt) return;
    const response = await fetch("/api/chat/resume", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        thread_id: threadId,
        decision,
        confirmed_at: decision === "confirmed" ? new Date().toISOString() : undefined
      })
    });
    if (!response.ok) return setError("暂时无法提交，请重试。");
    if (decision === "confirmed") {
      const draft = pendingInterrupt.draft;
      const target = lines.find(item => item.orderItemId === draft.orderItemId && item.productId === draft.productId);
      if (context.kind === "order" && context.orderId === draft.orderId && target?.orderItemId) {
        setLineId(target.orderItemId); setCount(String(draft.quantity)); setReason(draft.reason);
        setPreview(null); switchView("orders");
        if (draft.reason.trim()) {
          await refundOperation(() => requestPreview({
            orderId: draft.orderId, orderItemId: target.orderItemId!, productId: target.productId, quantity: draft.quantity
          }, draft.reason));
        }
      } else setError("请从对应的订单详情页打开订单服务，核对商品后预览。");
    }
    setPendingInterrupt(null);
    await loadHistory();
  }

  async function refundOperation(operation: () => Promise<void>) {
    if (refundLock.current) return;
    refundLock.current = true;
    setRefundBusy(true);
    setError("");
    try { await operation(); }
    catch { setError("连接中断，请重试当前操作，不要重复创建申请。"); }
    finally { refundLock.current = false; setRefundBusy(false); }
  }

  async function createPreview() {
    if (context.kind !== "order" || !line?.orderItemId || !canPreview || !reason.trim()) {
      return setError("请选择订单商品、退款数量并填写原因。");
    }
    const selection: RefundSelection = {orderId: context.orderId, orderItemId: line.orderItemId, productId: line.productId, quantity: Number(count)};
    await requestPreview(selection, reason);
  }

  async function requestPreview(selection: RefundSelection, reason: string) {
    setPreview(null);
    const nextTraceId = crypto.randomUUID();
    const response = await fetch("/api/refund/preview", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ threadId, ...selection, reason, agentTraceId: nextTraceId })
    });
    const body = await response.json();
    if (!response.ok || !body.data) return setError("暂时无法生成退款预览。");
    setPreview(body.data);
    setAgentTraceId(nextTraceId);
    setRefundIdempotencyKey(crypto.randomUUID());
    setError("");
  }

  async function confirmPreview() {
    if (!preview || !agentTraceId || !refundIdempotencyKey) return;
    const response = await fetch("/api/refund/confirm", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        threadId, actionToken: preview.actionToken,
        previewHash: preview.previewHash,
        agentTraceId,
        idempotencyKey: refundIdempotencyKey,
        confirmedAt: new Date().toISOString()
      })
    });
    const body: { data?: ConfirmedAfterSale } = await response.json();
    if (response.status === 503) return setError("提交结果暂未确认，请重试本次确认，不要重新预览。");
    if (!response.ok || !body.data) return setError("申请未完成，请检查订单状态和预览有效期。");
    const confirmed = body.data;
    setPreview(null);
    setAgentTraceId(null);
    setRefundIdempotencyKey(null);
    refreshAfterSale(value => value + 1);
    setAfterSaleIdForEvidence(confirmed.afterSaleId);
    setEvidenceObjectKeys([]);
    setHistory(previous => [...previous, {
      id: Date.now(), message_type: "refund_card", sender_type: "system",
      content: { message: `售后申请 ${confirmed.afterSaleId} 已创建。` },
      created_at: new Date().toISOString()
    }]);
  }

  async function submitEvidence() {
    if (!afterSaleIdForEvidence || evidenceFiles.length === 0 || uploadingEvidence) return;
    setUploadingEvidence(true);
    setError("");
    let objectKeys = evidenceObjectKeys;
    try {
      if (objectKeys.length === 0) {
        const uploaded: string[] = [];
        for (const file of evidenceFiles) {
          const form = new FormData();
          form.append("file", file);
          const response = await fetch("/api/after-sales/evidence/upload", { method: "POST", body: form });
          const body: { data?: { objectKey?: string } } = await response.json().catch(() => ({}));
          if (!response.ok || !body.data?.objectKey) {
            setEvidenceObjectKeys(uploaded);
            return setError("凭证上传失败，请重试。");
          }
          uploaded.push(body.data.objectKey);
          setEvidenceObjectKeys([...uploaded]);
        }
        objectKeys = uploaded;
      }
      const response = await fetch(`/api/after-sales/evidence/${encodeURIComponent(String(afterSaleIdForEvidence))}`, {
        method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ objectKeys })
      });
      if (!response.ok) return setError("暂时无法提交售后凭证。");
      setEvidenceFiles([]);
      setHistory(previous => [...previous, {
        id: Date.now(), message_type: "refund_card", sender_type: "system",
        content: { message: `凭证已添加到售后申请 ${afterSaleIdForEvidence}。` },
        created_at: new Date().toISOString()
      }]);
    } finally {
      setUploadingEvidence(false);
    }
  }

  async function createCancellationPreview() {
    const cancellationSelection = context.kind === "order" ? context : undefined;
    if (!cancellationSelection) return setError("请先选择待付款订单。");
    const nextTraceId = crypto.randomUUID();
    const response = await fetch("/api/order-cancellation/preview", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ orderId: cancellationSelection.orderId, agentTraceId: nextTraceId })
    });
    const body: { data?: CancellationPreview } = await response.json().catch(() => ({}));
    if (!response.ok || !body.data) return setError("此订单当前无法取消。");
    setCancellationPreview(body.data);
    setCancellationTraceId(nextTraceId);
    setCancellationIdempotencyKey(crypto.randomUUID());
    setError("");
  }

  async function confirmCancellationPreview() {
    if (!cancellationPreview || !cancellationTraceId || !cancellationIdempotencyKey) return;
    const response = await fetch("/api/order-cancellation/confirm", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        actionToken: cancellationPreview.actionToken, previewHash: cancellationPreview.previewHash,
        agentTraceId: cancellationTraceId, idempotencyKey: cancellationIdempotencyKey, confirmedAt: new Date().toISOString()
      })
    });
    const body: { data?: { orderId: number; status: "CANCELLED" } } = await response.json().catch(() => ({}));
    if (!response.ok || !body.data) return setError("订单状态可能已变更，请刷新后重试。");
    setCancellationPreview(null);
    setCancellationTraceId(null);
    setCancellationIdempotencyKey(null);
    setHistory(previous => [...previous, {
      id: Date.now(), message_type: "order_card", sender_type: "system",
      content: { message: `订单 ${body.data?.orderId} 已取消。` }, created_at: new Date().toISOString()
    }]);
  }

  async function updateHandoff(action: "request" | "cancel") {
    if (updatingHandoff.current) return;
    updatingHandoff.current = true;
    ++statusVersion.current;
    setRequestingHuman(true);
    setError("");
    try {
      const response = await fetch("/api/chat/request-human", {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ thread_id: threadId, action, expires_at: action === "cancel" ? handoff.expires_at : undefined })
      });
      if (!response.ok) return setError("人工客服状态更新失败，请重试。");
      const status = await response.json() as HandoffStatus;
      setNow(Date.now());
      setHandoff(previous => ({followups: previous.followups, ...status}));
      if (status.availability === "offline") setError("当前暂无人工客服在线，您可以继续咨询智能客服。");
      await loadHistory();
    } catch {
      setError("暂时无法更新人工客服状态，请稍后重试。");
    } finally {
      updatingHandoff.current = false;
      setRequestingHuman(false);
    }
  }

  const handoffLabel = handoffMode === "human" ? "人工客服已接入" : handoffMode === "pending_human" ? "等待人工客服接入" : "智能客服";
  const suggestions = context.kind === "product" ? ["这件商品有哪些规格？", "这件商品有货吗？", "这个规格多少钱？"]
    : context.kind === "order" ? ["我的订单到哪了？", "这笔订单如何申请售后？"] : ["怎么查物流？", "如何申请退货？"];

  function switchView(next: typeof view) {
    setView(next);
    setError("");
  }

  return <section className="support-widget" aria-label="客服对话">
    <div className="session-bar">
      <span className="mode"><i aria-hidden="true" />{handoffLabel}</span>
      {handoffMode === "agent" && <button className="text-action" onClick={() => void updateHandoff("request")} disabled={requestingHuman || streaming}>转人工客服</button>}
      {handoffMode === "pending_human" && <button className="text-action" onClick={() => void updateHandoff("cancel")} disabled={requestingHuman}>取消等待</button>}
    </div>
    {view === "chat" ? <div className="conversation" ref={transcript} onScroll={event => {
      const box = event.currentTarget;
      followLatest.current = box.scrollHeight - box.scrollTop - box.clientHeight < 40;
    }}>
      {history.length === 0 && handoffMode === "agent" && <section className="welcome">
        <div className="welcome-symbol" aria-hidden="true"><i/><i/><i/></div>
        <h2>您好，有什么可以帮您？</h2>
        <p>{context.kind === "product" && context.productName && <strong>{context.productName}<br/>{context.skuId && context.specLabel && <>已选 {context.specLabel}<br/></>}</strong>}{context.kind === "product" ? "可以问我这件商品的规格、库存或配送。" : context.kind === "order" ? "可以问我这笔订单的物流或售后问题。" : "关于商品、物流和售后，都可以在这里问我。"}</p>
        <div className="suggestions">{suggestions.map(prompt => <button key={prompt} onClick={() => { setQuestion(prompt); input.current?.focus(); }}>{prompt}</button>)}</div>
      </section>}
      <div className="messages" role="log" aria-label="聊天记录" aria-live="polite">
        {history.map(message => <article className={message.sender_type === "user" ? "message mine" : "message"} key={message.id}>
          <span className="sender">{message.sender_type === "user" ? "我" : message.sender_type === "admin" ? "人工客服" : message.sender_type === "agent" ? "智能客服" : "服务通知"}</span>
          {message.content.card?.version === 1 && typeof message.content.card.title === "string" && message.content.card.title.trim() && typeof message.content.card.detail === "string" && message.content.card.detail.trim() && ["order", "product"].includes(message.content.card.kind) ?
            <div className="tool-card">
              <strong>{message.content.card.title}</strong><small>查询于 {new Date(message.created_at).toLocaleString("zh-CN")}</small><p>{message.content.card.detail}</p>
              {message.content.card.kind === "order" && message.content.card.orderId && <>
                {message.content.card.actions?.includes("view_order") && <a target="_blank" rel="noopener noreferrer" href={`/#/pages/order/orderDetail?orderId=${encodeURIComponent(message.content.card.orderId)}`}>查看订单</a>}
                {context.kind === "order" && context.orderId === message.content.card.orderId &&
                  message.content.card.actions?.includes("order_service") && <button onClick={() => switchView("orders")}>订单服务</button>}
              </>}
            </div> : <p>{message.content.interrupt ? "退款草稿等待您确认。"
            : message.sender_type === "system" && message.content.message === "Customer requested a human support agent." ? "您已申请转人工客服。"
            : message.content.message || (message.message_type === "refund_card" ? "售后进度已更新。" : "会话状态已更新。")}</p>}
          {message.content.public_sources?.map(source => <small key={source}>参考政策 · {source}</small>)}
        </article>)}
      </div>
      {streaming && <p className="notice" role="status">{handoffMode === "agent" ? "客服正在回复…" : "正在发送…"}</p>}
      {handoffMode !== "agent" && <p className="notice">{handoffMode === "human" ? "人工客服的回复会显示在这里。"
        : secondsLeft > 0 ? `还可等待 ${Math.floor(secondsLeft / 60)} 分 ${secondsLeft % 60} 秒。若无人接入，将自动切回智能客服。`
        : "正在确认人工接入状态…"}</p>}
      {pendingInterrupt && <section className="tool-card" aria-label="确认退款草稿" role="alertdialog">
        <h3>核对退款草稿</h3><p>{pendingInterrupt.draft.reason}</p><p>订单 {pendingInterrupt.order_sn} · {pendingInterrupt.draft.productName} × {pendingInterrupt.draft.quantity}</p>
        <button disabled={refundBusy} onClick={() => void decide("confirmed")}>核对并预览</button><button onClick={() => void decide("cancelled")}>放弃</button>
      </section>}
    </div> : <div className="tools" key={view}>
      <button className="back" onClick={() => switchView("chat")}>‹ 返回对话</button>
      {view === "products" ? <section>
        <h2>查询商品</h2>
        <form className="search" onSubmit={searchProducts}>
          <input aria-label="商品关键词" placeholder="输入商品名称或关键词" value={productQuery} onChange={e => setProductQuery(e.target.value)} maxLength={200} />
          <button disabled={searching || !productQuery.trim()}>{searching ? "查询中…" : "查询"}</button>
        </form>
        {searched && !products.length && <p role="status">没有找到相关商品，试试其他关键词。</p>}
        {products.map(product => <article className="tool-card" key={product.id}>
          <strong>{product.name}</strong>
          <p>¥{product.promotionPrice ?? product.price} · 选择规格查看库存</p>
          {product.brandName && <p>{product.brandName}</p>}
          {product.description && <p>{product.description}</p>}
          <button onClick={() => void showProductDetail(product.id)} disabled={loadingProductId !== null}>{loadingProductId === product.id ? "加载中…" : "查看规格"}</button>
          {selectedProduct?.product.id === product.id && <div>
            {selectedProduct.skus.length ? <ul>{selectedProduct.skus.map(sku => <li key={sku.id}>{specLabel(sku)} · ¥{sku.promotionPrice ?? sku.price} · {sku.stock == null ? "库存待确认" : sku.stock > 0 ? `库存 ${sku.stock} 件` : "暂时缺货"}</li>)}</ul> : <p>暂无可购规格。</p>}
          </div>}
        </article>)}
      </section> : context.kind === "order" && <section>
        <h2>订单服务</h2><p className="order-no">订单 {context.orderSn ?? context.orderId}</p>
        {lines.length > 0 && <div className="tool-card">
          <h3>申请退款</h3>
          {remaining && !Object.values(remaining).some(value => value > 0) && <p>本订单暂无可退商品。</p>}
          {only ? <p>{only.productName} {only.spec} × 1</p> :
            <label>选择商品<select disabled={refundBusy} value={lineId ?? ""} onChange={e => {
              setLineId(Number(e.target.value) || undefined); setCount(""); setPreview(null);
            }}>
              <option value="">请选择商品和规格</option>
              {lines.map((item, index) => <option key={index} disabled={!item.orderItemId || !remaining?.[item.orderItemId]} value={item.orderItemId}>
                {index + 1}. {item.productName} {item.spec} × {item.quantity}
              </option>)}
            </select></label>}
          {!only && line && <label>退款数量（可退 {available} 件）
            <input type="number" min={1} max={available} disabled={refundBusy} value={count}
              onChange={e => { setCount(e.target.value); setPreview(null); }} />
          </label>}
          {lines.some(item => !item.orderItemId) && <p>部分商品缺少订单明细，请刷新订单后再试。</p>}
          <label>退款原因<input disabled={refundBusy} maxLength={500} value={reason} onChange={e => { setReason(e.target.value); setPreview(null); }} placeholder="请说明退款原因" /></label>
          <button onClick={() => void refundOperation(createPreview)} disabled={refundBusy || !canPreview || !reason.trim()}>预览退款</button>
          {preview && <div><p>{line?.productName} {line?.spec} × {count}<br/>退款金额 ¥{Number(preview.amount).toFixed(2)}<br/>有效期至 {new Date(preview.expiresAt).toLocaleString("zh-CN")}</p>
            <button disabled={refundBusy || !canPreview} onClick={() => void refundOperation(confirmPreview)}>确认申请退款</button></div>}
        </div>}
        {afterSaleIdForEvidence && <div className="tool-card"><h3>补充售后凭证</h3><p>售后单 {afterSaleIdForEvidence}，最多 3 个 JPG、PNG 或 PDF 文件，每个不超过 5 MiB。</p>
          <input type="file" aria-label="选择售后凭证" accept="image/jpeg,image/png,application/pdf" multiple onChange={event => {
            const files = Array.from(event.target.files ?? []).slice(0, 3);
            if (files.some(file => file.size === 0 || file.size > 5 * 1024 * 1024)) return setError("请选择非空且不超过 5 MiB 的文件。");
            setEvidenceFiles(files); setEvidenceObjectKeys([]);
          }} />
          <button onClick={() => void submitEvidence()} disabled={uploadingEvidence || !evidenceFiles.length}>{uploadingEvidence ? "上传中…" : "提交凭证"}</button>
        </div>}
        <div className="tool-card"><h3>取消订单</h3><p>仅待付款订单可以取消。</p>
          <button onClick={() => void createCancellationPreview()}>预览取消订单</button>
          {cancellationPreview && <div><p>有效期至 {new Date(cancellationPreview.expiresAt).toLocaleString("zh-CN")}</p><button onClick={() => void confirmCancellationPreview()}>确认取消订单</button></div>}
        </div>
      </section>}
    </div>}
    {error && <p className="error" role="alert">{error}</p>}
    {view === "chat" && <footer>
      <div className="shortcuts">
        <button onClick={() => switchView("products")}><i className="search-icon" aria-hidden="true"/>查商品</button>
        {context.kind === "order" && <button onClick={() => switchView("orders")}>订单服务</button>}
      </div>
      <form className="composer" onSubmit={ask}>
        <input ref={input} aria-label="咨询客服" placeholder={handoffMode === "agent" ? "输入您想咨询的问题…" : "给人工客服留言…"} value={question} maxLength={4000} onChange={event => setQuestion(event.target.value)} disabled={streaming || requestingHuman || disabledFollowup} />
        <button type="submit" disabled={!question.trim() || streaming || requestingHuman || disabledFollowup}>发送</button>
      </form>
    </footer>}
  </section>;
}
