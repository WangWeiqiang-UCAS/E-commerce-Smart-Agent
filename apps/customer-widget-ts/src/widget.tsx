"use client";

import { FormEvent, useCallback, useEffect, useRef, useState } from "react";

export type RefundSelection = { orderId: number; productId: number; quantity: number };
export type OrderCancellationSelection = { orderId: number; orderSn?: string };
export type StorefrontContext =
  | { kind: "general" }
  | { kind: "product"; productId: number }
  | { kind: "order"; orderId: number; orderSn?: string; items: { productId: number; productName: string; quantity: number }[] };
type Preview = { actionToken: string; previewHash: string; amount: number; expiresAt: string };
type CancellationPreview = { actionToken: string; previewHash: string; expiresAt: string };
type ConfirmedAfterSale = { actionId: number; afterSaleId: number; status: "APPLICATION_CREATED" };
type Product = { id: number; name: string; price: number; promotionPrice?: number; stock: number; brandName?: string; description?: string };
type Sku = { id: number; skuCode: string; price: number; promotionPrice?: number; stock: number };
type ProductDetail = { product: Product; skus: Sku[] };
type InterruptPayload = {
  kind: "refund_preview_confirmation";
  thread_id?: string;
  order_sn?: string;
  draft: { orderId: number; orderSn: string; productId: number; productName: string; quantity: number; reason: string };
};
type HistoryMessage = {
  id: number;
  message_type: string;
  sender_type: string;
  content: { message?: string; handoff?: unknown; interrupt?: unknown };
  created_at: string;
};
type HandoffStatus = { mode: "agent" | "pending_human" | "human"; expires_at?: string };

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
  const [now, setNow] = useState(Date.now);
  const statusVersion = useRef(0);
  const updatingHandoff = useRef(false);
  const secondsLeft = handoff.expires_at ? Math.max(0, Math.ceil((Date.parse(handoff.expires_at) - now) / 1000)) : 0;
  const [streaming, setStreaming] = useState(false);
  const [pendingInterrupt, setPendingInterrupt] = useState<InterruptPayload | null>(null);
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

  const loadHistory = useCallback(async () => {
    const response = await fetch(`/api/chat/history/${encodeURIComponent(threadId)}`, { cache: "no-store" });
    if (!response.ok) return;
    const messages = await response.json() as HistoryMessage[];
    if (!sending.current) setHistory(messages);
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
    if (!question.trim() || streaming || handoffMode !== "agent") return;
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
          context: context.kind === "product" ? { kind: "product", product_id: context.productId }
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
              const reply = { id: replyId, message_type: "text", sender_type: "agent", content: { message: assistant }, created_at: new Date().toISOString() };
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
    setPendingInterrupt(null);
    await loadHistory();
  }

  async function createPreview() {
    const selection = context.kind === "order" && context.items[0]
      ? { orderId: context.orderId, productId: context.items[0].productId, quantity: context.items[0].quantity }
      : undefined;
    if (!selection || !reason.trim()) return setError("请先选择订单商品并填写退款原因。");
    const nextTraceId = crypto.randomUUID();
    const response = await fetch("/api/refund/preview", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ ...selection, reason, agentTraceId: nextTraceId })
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
        actionToken: preview.actionToken,
        previewHash: preview.previewHash,
        agentTraceId,
        idempotencyKey: refundIdempotencyKey,
        confirmedAt: new Date().toISOString()
      })
    });
    const body: { data?: ConfirmedAfterSale } = await response.json();
    if (!response.ok || !body.data) return setError("暂时无法提交售后申请。");
    const confirmed = body.data;
    setPreview(null);
    setAgentTraceId(null);
    setRefundIdempotencyKey(null);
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
      setHandoff(status);
      await loadHistory();
    } catch {
      setError("暂时无法更新人工客服状态，请稍后重试。");
    } finally {
      updatingHandoff.current = false;
      setRequestingHuman(false);
    }
  }

  const handoffLabel = handoffMode === "human" ? "人工客服已接入" : handoffMode === "pending_human" ? "等待人工客服接入" : "智能客服";
  const suggestions = context.kind === "product" ? ["这件商品有哪些规格？", "这件商品有货吗？"]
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
        <p>{context.kind === "product" ? "可以问我这件商品的规格、库存或配送。" : context.kind === "order" ? "可以问我这笔订单的物流或售后问题。" : "关于商品、物流和售后，都可以在这里问我。"}</p>
        <div className="suggestions">{suggestions.map(prompt => <button key={prompt} onClick={() => { setQuestion(prompt); input.current?.focus(); }}>{prompt}</button>)}</div>
      </section>}
      <div className="messages" role="log" aria-label="聊天记录" aria-live="polite">
        {history.map(message => <article className={message.sender_type === "user" ? "message mine" : "message"} key={message.id}>
          <span className="sender">{message.sender_type === "user" ? "我" : message.sender_type === "admin" ? "人工客服" : message.sender_type === "agent" ? "智能客服" : "服务通知"}</span>
          <p>{message.content.interrupt ? "退款草稿等待您确认。"
            : message.sender_type === "system" && message.content.message === "Customer requested a human support agent." ? "您已申请转人工客服。"
            : message.content.message || (message.message_type === "refund_card" ? "售后进度已更新。" : "会话状态已更新。")}</p>
        </article>)}
      </div>
      {streaming && <p className="notice" role="status">客服正在回复…</p>}
      {handoffMode !== "agent" && <p className="notice">{handoffMode === "human" ? "人工客服的回复会显示在这里。"
        : secondsLeft > 0 ? `还可等待 ${Math.floor(secondsLeft / 60)} 分 ${secondsLeft % 60} 秒。若无人接入，将自动切回智能客服。`
        : "正在确认人工接入状态…"}</p>}
      {pendingInterrupt && <section className="tool-card" aria-label="确认退款草稿" role="alertdialog">
        <h3>确认退款草稿</h3><p>订单 {pendingInterrupt.order_sn} · {pendingInterrupt.draft.productName} × {pendingInterrupt.draft.quantity}</p>
        <button onClick={() => void decide("confirmed")}>确认申请</button><button onClick={() => void decide("cancelled")}>放弃</button>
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
          <p>¥{product.promotionPrice ?? product.price} · {product.stock > 0 ? `库存 ${product.stock} 件` : "暂时缺货"}</p>
          {product.brandName && <p>{product.brandName}</p>}
          {product.description && <p>{product.description}</p>}
          <button onClick={() => void showProductDetail(product.id)} disabled={loadingProductId !== null}>{loadingProductId === product.id ? "加载中…" : "查看规格"}</button>
          {selectedProduct?.product.id === product.id && <div>
            {selectedProduct.skus.length ? <ul>{selectedProduct.skus.map(sku => <li key={sku.id}>{sku.skuCode} · ¥{sku.promotionPrice ?? sku.price} · {sku.stock > 0 ? `库存 ${sku.stock} 件` : "暂时缺货"}</li>)}</ul> : <p>暂无可购规格。</p>}
          </div>}
        </article>)}
      </section> : context.kind === "order" && <section>
        <h2>订单服务</h2><p className="order-no">订单 {context.orderSn ?? context.orderId}</p>
        {context.items[0] && <div className="tool-card">
          <h3>申请退款</h3><p>{context.items[0].productName} × {context.items[0].quantity}</p>
          <label>退款原因<input value={reason} onChange={e => { setReason(e.target.value); setPreview(null); }} placeholder="请说明退款原因" /></label>
          <button onClick={() => void createPreview()} disabled={!reason.trim()}>预览退款</button>
          {preview && <div><p>退款金额 ¥{preview.amount}<br/>有效期至 {new Date(preview.expiresAt).toLocaleString("zh-CN")}</p><button onClick={() => void confirmPreview()}>确认申请退款</button></div>}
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
        <input ref={input} aria-label="咨询客服" placeholder={handoffMode === "agent" ? "输入您想咨询的问题…" : handoffLabel} value={question} maxLength={4000} onChange={event => setQuestion(event.target.value)} disabled={streaming || handoffMode !== "agent"} />
        <button type="submit" disabled={!question.trim() || streaming || handoffMode !== "agent"}>发送</button>
      </form>
    </footer>}
  </section>;
}
