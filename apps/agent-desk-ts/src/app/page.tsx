"use client";
import { useEffect, useRef, useState } from "react";

type ThreadSummary = { thread_id: string; message_count: number; last_message_at: string; last_sender_type?: string | null; last_content?: { message?: string } | null; mode: "agent" | "pending_human" | "human"; assigned_admin_id?: number | null; waiting_since?: string | null; expires_at?: string | null };
type ThreadMessage = { id: number; thread_id: string; message_type: string; sender_type: string; content: { message?: string; handoff?: unknown; interrupt?: unknown }; created_at: string };
type SupportOperator = { id: number; username: string; full_name: string };

export default function AgentDesk() {
  const activeThread = useRef<string | null>(null);
  const [username, setUsername] = useState("");
  const [password, setPassword] = useState("");
  const [authenticated, setAuthenticated] = useState(false);
  const [threads, setThreads] = useState<ThreadSummary[]>([]);
  const [selectedThread, setSelectedThread] = useState<string | null>(null);
  const [messages, setMessages] = useState<ThreadMessage[]>([]);
  const [reply, setReply] = useState("");
  const [note, setNote] = useState("");
  const [operators, setOperators] = useState<SupportOperator[]>([]);
  const [transferTarget, setTransferTarget] = useState("");
  const [transferReason, setTransferReason] = useState("");
  const [error, setError] = useState("");

  async function loadThreads(): Promise<boolean> {
    const response = await fetch("/api/threads", { cache: "no-store" });
    if (response.status === 401) { setAuthenticated(false); return false; }
    if (!response.ok) { setError("暂时无法加载会话。"); return false; }
    setThreads(await response.json() as ThreadSummary[]);
    setError("");
    return true;
  }
  async function loadOperators() {
    const response = await fetch("/api/support-operators", { cache: "no-store" });
    if (response.ok) setOperators(await response.json() as SupportOperator[]);
  }
  async function login(event: React.FormEvent) {
    event.preventDefault();
    const response = await fetch("/api/session/login", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ username, password }) });
    if (!response.ok) return setError("登录失败，请检查账号和坐席权限。");
    setAuthenticated(true);
    await loadThreads();
    await loadOperators();
  }
  async function logout() {
    await fetch("/api/session/logout", { method: "POST" });
    window.history.replaceState(null, "", window.location.pathname);
    activeThread.current = null;
    setAuthenticated(false); setThreads([]); setMessages([]); setSelectedThread(null); setOperators([]);
  }
  async function openThread(threadId: string) {
    if (threadId !== selectedThread) {
      setMessages([]); setNote(""); setReply(""); setTransferReason(""); setTransferTarget("");
    }
    activeThread.current = threadId;
    setSelectedThread(threadId);
    window.history.replaceState(null, "", `#thread=${encodeURIComponent(threadId)}`);
    const response = await fetch(`/api/threads/${encodeURIComponent(threadId)}`, { cache: "no-store" });
    if (!response.ok) return setError("暂时无法加载消息。");
    const transcript = await response.json() as ThreadMessage[];
    if (activeThread.current !== threadId) return;
    setMessages(transcript);
    setError("");
  }
  const selectedSummary = threads.find(thread => thread.thread_id === selectedThread);
  async function takeOver() {
    if (!selectedThread) return;
    const response = await fetch(`/api/threads/${encodeURIComponent(selectedThread)}/takeover`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ expires_at: selectedSummary?.expires_at }) });
    if (response.status === 409) { await loadThreads(); return setError("接待状态发生变化，请刷新后重试。"); }
    if (!response.ok) return setError("暂时无法接管会话。");
    await loadThreads(); await openThread(selectedThread);
  }
  async function returnToAgent() {
    if (!selectedThread) return;
    const response = await fetch(`/api/threads/${encodeURIComponent(selectedThread)}/return-to-agent`, { method: "POST" });
    if (!response.ok) return setError("仅接待坐席可交还会话。");
    await loadThreads(); await openThread(selectedThread);
  }
  async function sendReply(event: React.FormEvent) {
    event.preventDefault();
    if (!selectedThread || !reply.trim()) return;
    const response = await fetch(`/api/threads/${encodeURIComponent(selectedThread)}/messages`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ message: reply.trim() }) });
    if (!response.ok) return setError("请先接管会话再发送回复。");
    setReply("");
    await openThread(selectedThread);
  }
  async function addNote(event: React.FormEvent) {
    event.preventDefault();
    if (!selectedThread || !note.trim()) return;
    const response = await fetch(`/api/threads/${encodeURIComponent(selectedThread)}/notes`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ message: note.trim() }) });
    if (!response.ok) return setError("仅接待坐席可添加内部备注。");
    setNote("");
    await openThread(selectedThread);
  }
  async function transferThread(event: React.FormEvent) {
    event.preventDefault();
    if (!selectedThread || !transferTarget) return;
    const response = await fetch(`/api/threads/${encodeURIComponent(selectedThread)}/transfer`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ target_admin_id: Number(transferTarget), reason: transferReason || undefined }) });
    if (!response.ok) return setError("转交失败，请刷新后重试。");
    setTransferReason(""); setTransferTarget("");
    await loadThreads(); await openThread(selectedThread);
  }
  useEffect(() => {
    void (async () => {
      const restored = await loadThreads();
      if (!restored) return;
      setAuthenticated(true);
      await loadOperators();
      const match = /^#thread=(.+)$/.exec(window.location.hash);
      if (match) await openThread(decodeURIComponent(match[1]));
    })();
  }, []);
  useEffect(() => {
    if (!authenticated) return;
    const timer = window.setInterval(() => {
      void loadThreads();
      if (selectedThread) void openThread(selectedThread);
    }, 5000);
    return () => window.clearInterval(timer);
  }, [authenticated, selectedThread]);

  return <main>
    <h1>商城客服工作台</h1>
    {!authenticated ? <form onSubmit={login}>
      <label>坐席账号<input value={username} onChange={event => setUsername(event.target.value)} required /></label>
      <label>密码<input type="password" value={password} onChange={event => setPassword(event.target.value)} required /></label>
      <button type="submit">登录</button>
    </form> : <>
      <section><h2>会话队列</h2>
        <button onClick={() => void loadThreads()}>刷新</button><button onClick={() => void logout()}>退出</button>
        {threads.length === 0 && <p role="status">暂时没有会话</p>}
        <ul>{[...threads].sort((a,b) => Number(b.mode === "pending_human") - Number(a.mode === "pending_human")).map(thread => <li key={thread.thread_id}><button onClick={() => void openThread(thread.thread_id)}>
          会话 {thread.thread_id.slice(-6)} · {thread.message_count} 条 · {thread.mode === "human" ? "人工接待" : thread.mode === "pending_human" ? "等待接入" : "智能客服"} · {thread.last_content?.message?.slice(0, 60) ?? "暂无消息"}
          {thread.mode === "pending_human" && thread.expires_at && <small>{thread.waiting_since && <> · 已等待 {Math.max(0, Math.floor((Date.now() - Date.parse(thread.waiting_since)) / 1000))} 秒</>} · 剩余 {Math.max(0, Math.ceil((Date.parse(thread.expires_at) - Date.now()) / 1000))} 秒</small>}
        </button></li>)}</ul>
      </section>
      {selectedThread && <section aria-label="聊天记录">
        <h2>会话 {selectedThread.slice(-6)}</h2>
        <p role="status">{selectedSummary?.mode === "human" ? "人工接待中" : selectedSummary?.mode === "pending_human" ? "顾客正在等待接入" : "智能客服接待中"}</p>
        {selectedSummary?.mode === "human" ? <button onClick={() => void returnToAgent()}>交还智能客服</button> : <button onClick={() => void takeOver()}>接管会话</button>}
        <aside>最近问题 · {messages.filter(m => m.sender_type === "user").at(-1)?.content.message || "暂无提问"}</aside>
        {messages.map(message => <article key={message.id} data-sender={message.sender_type}><strong>{({internal:"内部备注", user:"顾客", agent:"智能客服", admin:"人工客服"} as Record<string,string>)[message.sender_type] ?? "服务通知"}</strong> <time>{new Date(message.created_at).toLocaleString()}</time><p>{message.content.message}</p>
          {message.sender_type === "agent" && message.content.message && <button type="button" onClick={() => setReply(message.content.message ?? "")}>
            用作回复草稿
          </button>}
          {message.message_type === "refund_card" && <p role="status">已记录售后请求，处理结果以商城审核为准。</p>}
          {message.message_type === "audit_card" && <p role="status">等待顾客确认</p>}
        </article>)}
        {selectedSummary?.mode === "human" && <>
          <form onSubmit={sendReply}><label>回复顾客<textarea value={reply} onChange={event => setReply(event.target.value)} required maxLength={4000} /></label><p role="status">请先核对草稿，再手动发送。</p><button type="submit">发送回复</button></form>
          <form onSubmit={addNote}><label>内部备注<textarea value={note} onChange={event => setNote(event.target.value)} required maxLength={4000} /></label><p role="status">仅坐席可见，顾客不会收到这条备注。</p><button type="submit">保存备注</button></form>
          <form onSubmit={transferThread}><label>转交给<select value={transferTarget} onChange={event => setTransferTarget(event.target.value)} required><option value="">选择接待坐席</option>{operators.map(operator => <option value={operator.id} key={operator.id}>{operator.full_name} ({operator.username})</option>)}</select></label><label>转交原因（选填）<input value={transferReason} onChange={event => setTransferReason(event.target.value)} maxLength={500} /></label><button type="submit">转交会话</button></form>
        </>}
      </section>}
    </>}
    {error && <p role="alert">{error}</p>}
  </main>;
}
