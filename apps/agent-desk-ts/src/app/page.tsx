"use client";

import { createContext, useContext, useEffect, useRef, useState } from "react";

type Mode = "agent" | "pending_human" | "human";
type Thread = {
  thread_id: string; message_count: number; last_message_at: string;
  last_sender_type?: string; last_content?: { message?: string }; mode: Mode; assigned_to_me: boolean;
  assigned_admin_id?: number; waiting_since?: string; expires_at?: string;
};
type Message = {
  id: number; sender_type: string; content: { message?: string }; created_at: string;
};
type Operator = { id: number; full_name: string; username: string };
const modes = { pending_human: "等待接入", human: "人工接待", agent: "智能客服" };
const filters = { all: "全部", pending_human: "待接入", human: "人工", agent: "智能" };
const senders: Record<string,string> = { user: "顾客", admin: "人工客服", internal: "内部备注", agent: "智能客服" };
const paths = {
  headset: "M3 14v-2a9 9 0 0 1 18 0v5a4 4 0 0 1-4 4h-4 M3 12h4v6H5a2 2 0 0 1-2-2z M21 12h-4v6h3",
  search: "M17 10a7 7 0 1 1-14 0 7 7 0 1 1 14 0 M15 15l6 6",
  refresh: "M20 10A8 8 0 1 0 19 16 M20 4v6h-6",
  chat: "M20 14a4 4 0 0 1-4 4H9l-6 3V8a4 4 0 0 1 4-4h9a4 4 0 0 1 4 4z M8 9h7 M8 13h4",
  person: "M16 8a4 4 0 1 1-8 0 4 4 0 1 1 8 0 M4 21a8 7 0 0 1 16 0",
  exit: "M10 4H4v16h6 M9 12h12l-5-5 M21 12l-5 5",
  send: "M3 3l18 9-18 9 3-9z M6 12h15",
  note: "M14 4H4v16h16V10 M10 11l8-8 3 3-8 8-4 1z",
  transfer: "M3 8h17l-4-4 M21 16H4l4 4",
  clock: "M21 12a9 9 0 1 1-18 0 9 9 0 1 1 18 0 M12 7v5l3 2",
};
function Icon({ name }: { name: keyof typeof paths }) {
  return <svg viewBox="0 0 24 24" aria-hidden="true" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round"><path d={paths[name]}/></svg>;
}
function time(value: string) {
  const date = new Date(value);
  return date.toLocaleTimeString("zh-CN", { hour: "2-digit", minute: "2-digit" });
}
const Clock = createContext(0);
function QueueClock({ children }: { children: React.ReactNode }) {
  const [now, tick] = useState(Date.now);
  useEffect(() => {
    const id = setInterval(() => tick(Date.now()), 1000);
    return () => clearInterval(id);
  }, []);
  return <Clock.Provider value={now}>{children}</Clock.Provider>;
}
function Waiting({ thread }: { thread: Thread }) {
  const now = useContext(Clock);
  if (!thread.expires_at) return null;
  const left = Math.max(0, Math.ceil((Date.parse(thread.expires_at) - now) / 1000));
  return <small className="wait"><Icon name="clock"/>{thread.waiting_since &&
    <>已等待 {Math.max(0, Math.floor((now - Date.parse(thread.waiting_since)) / 1000))} 秒 · </>}
    {left ? "剩余 " + left + " 秒" : "正在更新状态"}</small>;
}
async function post(path: string, body: object) {
  return fetch(path, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) }).catch(() => null);
}

export default function AgentDesk() {
  const [authenticated, setAuthenticated] = useState(false);
  const [threads, setThreads] = useState<Thread[]>([]);
  const [operators, setOperators] = useState<Operator[]>([]);
  const [selected, select] = useState("");
  const [filter, setFilter] = useState<keyof typeof filters>("all");
  const [query, setQuery] = useState("");
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  const version = useRef(0);
  function choose(id: string) {
    select(id);
    window.history.replaceState(null, "", id ? "#thread=" + encodeURIComponent(id) : location.pathname);
  }
  function reset() {
    version.current++;
    setAuthenticated(false); setThreads([]); setOperators([]); choose("");
    setQuery(""); setFilter("all"); setError("");
  }
  async function refresh(restore = false) {
    const current = ++version.current;
    try {
      const res = await fetch("/api/threads", { cache: "no-store" });
      if (current !== version.current) return;
      if (res.status === 401) {
        if (authenticated) { reset(); setError("会话已过期，请重新登录。"); }
        return;
      }
      if (!res.ok) throw Error();
      const rows: Thread[] = await res.json();
      if (current !== version.current) return;
      setThreads(rows); setError(""); setAuthenticated(true);
      if (restore) {
        const match = rows.find(t => "#thread=" + encodeURIComponent(t.thread_id) === location.hash);
        if (match) select(match.thread_id);
      }
    } catch {
      if (current === version.current) setError("无法更新队列，请检查网络并刷新。");
    }
  }
  useEffect(() => { void refresh(true); }, []);
  useEffect(() => {
    if (!authenticated) return;
    const controller = new AbortController();
    fetch("/api/support-operators", { signal: controller.signal }).then(async r => {
      if (r.ok) setOperators(await r.json());
    }).catch(() => {});
    const timer = setInterval(() => void refresh(), 5000);
    return () => { clearInterval(timer); controller.abort(); };
  }, [authenticated]);
  async function login(e: React.FormEvent<HTMLFormElement>) {
    e.preventDefault();
    const data = new FormData(e.currentTarget);
    setBusy(true);
    const response = await post("/api/session/login", Object.fromEntries(data));
    if (response?.ok) await refresh(true);
    else setError("登录失败，请检查账号和坐席权限。");
    setBusy(false);
  }
  async function logout() {
    if ((await post("/api/session/logout", {}))?.ok) reset();
    else setError("退出失败，请重试。");
  }
  const brand = <h1><Icon name="headset"/>商城客服工作台</h1>;
  if (!authenticated) return <main className="login"><form onSubmit={login}>
    {brand}
    <label>坐席账号<input name="username" autoComplete="username" required /></label>
    <label>密码<input name="password" type="password" autoComplete="current-password" required /></label>
    {error && <p role="alert">{error}</p>}
    <button className="primary" disabled={busy}>登录</button>
  </form></main>;

  const current = threads.find(t => t.thread_id === selected);
  const visible = threads.filter(t => (filter === "all" || filter === t.mode) &&
    (t.thread_id.slice(-6) + " " + (t.last_content?.message ?? "")).toLowerCase().includes(query.trim().toLowerCase()))
    .sort((a,b) => a.mode === "pending_human" && b.mode === "pending_human"
      ? (a.expires_at ?? "").localeCompare(b.expires_at ?? "")
      : Number(b.mode === "pending_human") - Number(a.mode === "pending_human"));
  return <QueueClock>
    <header>{brand}<button onClick={logout}><Icon name="exit"/>退出</button></header>
    <main className={"desk" + (current ? " chosen" : "")}>
      <nav aria-label="会话队列">
        <div className="row"><h2>会话队列 <small>{threads.length}</small></h2>
          <button onClick={() => void refresh()}><Icon name="refresh"/>刷新</button></div>
        <label className="search"><Icon name="search"/><input type="search" aria-label="搜索会话" placeholder="搜索会话尾号或最新消息" value={query} onChange={e => setQuery(e.target.value)}/></label>
        <div className="filters">{(Object.keys(filters) as (keyof typeof filters)[]).map(key =>
          <button key={key} aria-pressed={filter === key} onClick={() => setFilter(key)}>{filters[key]}
            {key === "pending_human" && <b>{threads.filter(t => t.mode === key).length}</b>}</button>)}</div>
        {error && <p role="alert">{error}</p>}
        <ul>{visible.map(t => <li key={t.thread_id}><button aria-current={t === current} onClick={() => choose(t.thread_id)}>
          <span className="row"><strong>会话 {t.thread_id.slice(-6)}</strong><time>{time(t.last_message_at)}</time></span>
          <span className="preview">{t.last_sender_type === "internal" ? "内部备注" : t.last_content?.message || "暂无消息"}</span>
          <span className="line"><span className={t.mode}>{t.assigned_to_me ? "我在接待" : modes[t.mode]}</span>
            {t.mode === "pending_human" ? <Waiting thread={t}/> : <small>{t.message_count} 条消息</small>}</span>
        </button></li>)}</ul>
        {!visible.length && <p className="empty">{threads.length ? "没有匹配的会话" : "暂时没有会话"}</p>}
      </nav>
      {current ? <Conversation key={current.thread_id} thread={current} operators={operators} refresh={refresh} back={() => choose("")}/>
        : <section className="empty welcome"><Icon name="chat"/><h2>选择会话查看消息</h2>等待接入的顾客优先显示，剩余时间最短的排在最前。</section>}
    </main>
  </QueueClock>;
}

type ConversationProps = { thread: Thread; operators: Operator[]; refresh: () => Promise<void>; back: () => void };
function Conversation({ thread, operators, refresh, back }: ConversationProps) {
  const [messages, setMessages] = useState<Message[]>([]);
  const [reply, setReply] = useState("");
  const [note, setNote] = useState("");
  const [transfer, setTransfer] = useState(false);
  const [sending, setSending] = useState(false);
  const [error, setError] = useState("");
  const [offline, setOffline] = useState(false);
  const [details, setDetails] = useState(false);
  const log = useRef<HTMLDivElement>(null);
  const stick = useRef(true);
  const version = useRef(0);
  const base = "/api/threads/" + encodeURIComponent(thread.thread_id);
  const mine = thread.mode === "human" && thread.assigned_to_me;
  const waiting = thread.mode === "pending_human";
  const lastQuestion = messages.filter(m => m.sender_type === "user").at(-1)?.content.message;
  const targets = operators.filter(o => o.id !== thread.assigned_admin_id);
  async function load() {
    const current = ++version.current;
    try {
      const res = await fetch(base, { cache: "no-store" });
      if (!res.ok) throw Error();
      const rows: Message[] = await res.json();
      if (current === version.current) { setMessages(rows); setOffline(false); }
    } catch { if (current === version.current) setOffline(true); }
  }
  useEffect(() => {
    void load();
    const timer = setInterval(() => void load(), 5000);
    return () => { clearInterval(timer); version.current++; };
  }, [base]);
  useEffect(() => {
    if (log.current && stick.current) log.current.scrollTop = log.current.scrollHeight;
  }, [messages.at(-1)?.id, mine, details]);
  useEffect(() => {
    if (!mine) { setReply(""); setNote(""); setTransfer(false); }
  }, [mine]);

  async function act(action: "messages" | "notes" | "transfer" | "takeover" | "return-to-agent", body: object = {}) {
    if (sending) return;
    setSending(true); setError("");
    const res = await post(base + "/" + action, body);
    if (res?.ok) {
      if (action === "messages") setReply("");
      if (action === "notes") setNote("");
      setTransfer(false); stick.current = true;
    } else setError(res?.status === 409 ? "接待状态发生变化，请核对会话。" : "操作未确认，请核对最新记录后再试。");
    await Promise.all([load(), refresh()]);
    setSending(false);
  }
  function submitReply(e: React.FormEvent) {
    e.preventDefault();
    if (mine && reply.trim()) void act("messages", { message: reply.trim() });
  }
  function submitTransfer(e: React.FormEvent<HTMLFormElement>) {
    e.preventDefault();
    const form = new FormData(e.currentTarget);
    void act("transfer", { target_admin_id: Number(form.get("target")), reason: form.get("reason") || undefined });
  }
  const status = waiting ? "顾客正在等待接入" : mine ? "人工接待中" : thread.mode === "human" ? "其他坐席接待中" : "智能客服接待中";
  return <>
    <section className="conversation" aria-label="聊天记录">
      <div className="row toolbar">
        <button className="back" onClick={back}>‹ 队列</button>
        <h2>会话 {thread.thread_id.slice(-6)}</h2>
        <span className={thread.mode} role="status">{status}</span>
        <button className="more" onClick={() => setDetails(true)}>详情</button>
        {mine && <button className="outline" disabled={sending} onClick={() => act("return-to-agent")}>交还智能客服</button>}
      </div>
      <div ref={log} className="log" role="log" aria-label="消息记录" onScroll={e => {
        const el = e.currentTarget;
        stick.current = el.scrollHeight - el.clientHeight - el.scrollTop < 60;
      }}>
        {messages.map(message => {
          const sender = message.sender_type;
          const text = message.content.message;
          return <article key={message.id} data-sender={sender}>
            {senders[sender] && <div className="avatar"><Icon name={sender === "user" ? "person" : sender === "internal" ? "note" : sender === "agent" ? "chat" : "headset"}/></div>}
            <div className="bubble">
              <div className="byline">{senders[sender] || "服务通知"} <time title={new Date(message.created_at).toLocaleString("zh-CN")}>{time(message.created_at)}</time></div>
              <p>{text || "消息暂不可用"}</p>
              {mine && message.sender_type === "agent" && text &&
                <button disabled={sending} onClick={() => setReply(prev => prev ? prev + "\n" + text : text)}>用作回复草稿</button>}
            </div>
          </article>;
        })}
      </div>
      {(offline || error) && <p role="alert">{offline ? "消息更新失败，正在重试。" : error}</p>}
      {mine ? <form className="composer" onSubmit={submitReply}>
        <label>回复顾客<textarea placeholder="输入回复内容，Ctrl + Enter 发送" maxLength={4000} value={reply} disabled={sending}
          onChange={e => setReply(e.target.value)}
          onKeyDown={e => {
            if ((e.ctrlKey || e.metaKey) && e.key === "Enter" && !e.nativeEvent.isComposing) {
              e.preventDefault(); e.currentTarget.form?.requestSubmit();
            }
          }}/></label>
        <div className="row"><small>请先核对草稿，再手动发送。</small>
          <button className="primary" disabled={sending || !reply.trim()}><Icon name="send"/>发送回复</button></div>
      </form> : <footer className="row">
        {waiting ? <Waiting thread={thread}/> : <small>{status}</small>}
        {thread.mode !== "human" && <button className="primary" disabled={sending || offline} onClick={() => act("takeover", { expires_at: thread.expires_at })}><Icon name="headset"/>接管会话</button>}
      </footer>}
    </section>
    {details && <button className="shade" aria-label="关闭详情" onClick={() => setDetails(false)}/>}
    <aside className={details ? "show" : ""}>
      <div className="row"><h2>会话详情</h2><button className="more" onClick={() => setDetails(false)}>关闭</button></div>
      <h3><Icon name="chat"/>最近问题</h3>
      <p className="question">{lastQuestion || "暂无顾客提问"}</p>
      <dl><dt>接待状态</dt><dd>{status}</dd>
        <dt>消息数量</dt><dd>{thread.message_count} 条</dd>
        <dt>最近更新</dt><dd>{new Date(thread.last_message_at).toLocaleString("zh-CN", {month:"numeric", day:"numeric", hour:"2-digit", minute:"2-digit"})}</dd></dl>
      {mine ? <>
        <form className="notes" onSubmit={e => { e.preventDefault(); if (note.trim()) void act("notes", { message: note.trim() }); }}>
          <label><span><Icon name="note"/>内部备注</span>
            <textarea disabled={sending} value={note} onChange={e => setNote(e.target.value)} placeholder="记录处理进度或交接事项" maxLength={4000}/></label>
          <small>仅坐席可见，顾客不会收到这条备注。</small>
          <button className="outline" disabled={sending || !note.trim()}>保存备注</button>
        </form>
        <button className="toggle" aria-expanded={transfer} onClick={() => setTransfer(!transfer)}><Icon name="transfer"/>转交会话<span>{transfer ? "−" : "+"}</span></button>
        {transfer && (targets.length ? <form onSubmit={submitTransfer}>
          <label>转交给<select name="target" required defaultValue=""><option value="">选择接待坐席</option>{targets.map(o =>
            <option key={o.id} value={o.id}>{o.full_name} ({o.username})</option>)}</select></label>
          <label>转交原因（选填）<input name="reason" maxLength={500}/></label>
          <button className="outline" disabled={sending}>确认转交</button>
        </form> : <p>暂无其他可选坐席</p>)}
      </> : <p className="hint">{thread.mode === "human" ? "仅当前接待坐席可回复或添加备注。" : "接管后可以回复顾客、记录内部备注或转交给其他坐席。"}</p>}
      {details && error && <p role="alert">{error}</p>}
    </aside>
  </>;
}
