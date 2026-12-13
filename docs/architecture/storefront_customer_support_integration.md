# 商城内嵌客服 Agent 设计方案

状态：已按本文实施代码并通过商城、客服台和客服 BFF 的 Docker 构建；Compose 启动后的端到端业务验收仍需执行。

## 1. 背景与目标

项目目标文档 `target.md` 要求把 `customer-widget` 做成商城中的悬浮客服。目前商城 `mall-app-web` 已通过 Compose 提供桌面与移动 H5 页面，但页面没有客服入口。已有的 `customer-widget-ts` 是 React 组件，能够展示 Agent 流式回复、历史、售后确认等；`agent-bff-ts` 提供浏览器 API；`agent-desk-ts` 提供人工客服工作台。这些模块尚未组成顾客从商城发起对话的完整链路。

本设计的目标是让已登录会员在商城任意主要页面打开客服，围绕当前商品或订单提问，并可从 Agent 会话转交人工。商城登录一次即可使用客服；订单、退款和取消订单的安全边界仍由 Java 商城服务和 BFF 执行。

### 完成后的用户路径

1. 会员在商城登录，浏览首页、商品、购物车或订单时可看见“在线客服”悬浮按钮；商品详情和订单详情另有上下文入口。
2. 点击按钮打开站内对话面板，发送文字后收到流式 Agent 回复。关闭、刷新或跳页后，重新打开可恢复同一会员的会话。
3. Agent 可以搜索商品、查询当前会员的订单和物流。订单相关动作先预览，再由会员明确确认；支付退款继续由 Java 状态机负责。
4. 会员主动请求人工或 Agent 建议人工时，会话进入待接管队列。客服在工作台接管、回复、转派或交还 Agent；会员在面板内看见状态和回复。

### 范围

- 本期覆盖商城 H5 桌面与移动浏览器、已登录会员、文字客服、商品与订单上下文、现有售后确认、人工接管。
- 暂不承诺匿名咨询、原生小程序内嵌 React、实时 WebSocket、客服主动呼出及外部社交渠道。若小程序也要客服，后续用同一 BFF 协议实现原生页面。
- `apps/customer-widget-ts` 的退款/取消订单能力沿用现有 Java 校验，不让商城前端直接调用 Agent 内部写接口。

## 2. 现状与关键差距

| 环节 | 已有能力 | 需要补齐 |
| --- | --- | --- |
| 商城前台 | uni-app/Vue3 H5；会员 token 存在 `uni` storage；桌面头和业务页面可扩展 | 全局客服入口、面板、登录回跳、页面上下文 |
| 客服组件 | `CustomerSupportWidget` 处理 SSE、历史、退款/取消订单确认、人工状态展示 | 可直接访问的 React 宿主页面、中文商城交互与上下文初始化 |
| Agent BFF | 聊天、历史、恢复、售后 API；HttpOnly 会员 Cookie | 商城 token 换会话、会话状态 API、顾客请求人工 API |
| Agent 运行时 | Java 会员身份验证、按会员隔离 thread、消息持久化 | 待人工接管状态、请求人工的持久事件与队列展示 |
| 人工工作台 | 管理员登录、接管、回复、转派、交还 | 顾客发起的待接管队列和清晰的状态提示 |
| 部署 | 商城 `:5173`、BFF `:3000`、工作台 `:3001` 是独立服务 | 商城同源代理、SSE 配置、依赖和健康检查 |

当前 BFF 的 `/api/session/login` 要求再次提交用户名和密码；不能把商城已存密码拿来做客服登录。当前 `assertSameOrigin` 对缺失 `Origin` 的请求不拒绝，故不能单独作为新增 token 交换接口的 CSRF 保护。当前工作台可以接管已有会话，但顾客没有“请求人工”接口。以上都是实施前置工作。

## 3. 推荐架构

```text
浏览器 http://localhost:5173
  ├─ /、商城路由             ──> mall_web / uni-app H5
  ├─ /support               ──> agent_bff / React 客服宿主
  ├─ /_next/*               ──> agent_bff / 客服页面资源
  └─ /api/*                 ──> agent_bff / 会话、聊天、售后 API
                                      ├─> app:8000 / Agent、历史、人工状态
                                      └─> commerce-java:8085 / 会员与业务动作

人工客服浏览器 :3001 ──> agent_desk ──> app:8000 管理员 API
```

商城保持 Vue 页面和现有 Java 商品/订单 API。BFF 增加 `/support` React 宿主页面，加载现有 `CustomerSupportWidget`。商城悬浮面板内嵌同源 `/support` 页面；组件的 `/api/*` 请求自然落在商城同源代理上。这样不用同时维护 Vue 和 React 两套售后确认实现。

开发环境可保留 `:3000` 直连调试，但顾客正式入口只暴露商城域名。生产环境通过同一域名的网关实现同样的路由；不在浏览器里写死 `localhost:3000`。

### 3.1 为什么选择同源宿主

- 现有 Widget 使用相对路径 `fetch('/api/...')`，需要与 BFF API 同源。
- BFF 会话使用 HttpOnly Cookie；同源请求免去跨站 Cookie 与复杂 CORS 配置。
- Vue 商城通过 iframe 承载 React 组件，可独立构建。双方只交换非敏感页面上下文，不交换会员 token、密码或后台密钥。

需要在桌面与窄屏下验证 iframe 的滚动、焦点和层级。若 iframe 在移动浏览器体验不达标，再为移动 H5 增加基于相同 BFF 协议的 Vue 壳；服务端协议不变。

## 4. 商城页面与交互

### 4.1 入口位置

- 在 H5 全局页面容器挂载一个 `SupportLauncher`，固定在右下角。桌面端展开为约 400–440 px 宽的对话面板；移动端以全屏抽屉呈现，避开底部 tab bar、结算条和浏览器安全区。
- 商品详情页在购买区域增加“咨询此商品”；订单详情页在订单操作区域增加“咨询此订单”。首页、分类、商品列表、购物车、个人中心通过全局悬浮按钮进入。
- 小程序构建须用 `#ifdef H5` 隔离 iframe 宿主，不把无效入口编进小程序。按钮文案、未读状态、加载失败和 Agent/人工状态均使用中文。

### 4.2 未登录、关闭和刷新

- 点击入口时先检查商城登录态，并以 `/sso/info` 的有效结果为准。未登录跳商城登录页，记录仅含业务页面路径的回跳信息；登录后返回原页并打开客服。不得仅凭 Pinia 中有会员信息就认定 token 有效。
- 面板关闭只隐藏界面，不结束 thread。切页、刷新后按当前会员恢复 thread 和最近历史；登出立即关闭面板、清理 BFF Cookie 和本地 thread 映射。
- 对话请求收到 401 时，清理无效客服会话，提示重新登录；BFF 或 Agent 不可用时显示“客服暂时不可用，请稍后重试”，商城购物流程不被阻断。

### 4.3 上下文传递

商城只向客服宿主发送经过校验的业务标识，例如 `{type:'product', productId}`、`{type:'order', orderId}`，以及订单商品项的 `{productId, quantity}`。不得发送收货人、电话、地址、会员 token 或商品详情全文。

商品页允许生成“我想咨询这件商品”的可编辑草稿；订单页显示“咨询此订单”，退款和取消订单按钮仅在 BFF 读取并确认该订单属于当前会员、且满足 Java 业务状态后展示。前端传入的 ID 是提示，不是授权依据。BFF 或 Agent 必须通过 Java 的会员限定接口重新取数，不能信任传入的价格、状态或归属。

iframe 加载完成后由父页面通过 `postMessage` 传上下文；双方检查精确 `origin`、消息类型和版本，并限制数字 ID 范围。必要时 URL 只携带无敏感性的页面类型或商品 ID；不把 token、密码、订单明细或聊天文本放进 URL。客服宿主把上下文传给 Widget，Widget 不自动发送消息或执行业务动作。

## 5. 登录态与安全设计

### 5.1 单次登录衔接

新增 `POST /api/session/exchange`，由商城 H5 在打开客服前通过同源 `/api/` 调用：

```http
POST /api/session/exchange
Origin: http://localhost:5173
Authorization: Bearer <商城会员 token>
Content-Type: application/json

{}
```

流程如下：

1. BFF 对该接口强制检查精确 `Origin`、`Host`/代理转发主机和允许的商城域名；拒绝跨站、缺失或格式异常的 `Origin`，并限制请求体与频率。不要把 token 放在 URL、`postMessage` 或日志里。
2. BFF 将 token 作为服务端请求的 Authorization 调用 Java `/agent/commerce/identity`，要求 HTTP 成功且业务 `code` 成功、身份字段有效。BFF 不自行解析 token 来代替 Java 校验。
3. 验证成功后 BFF 设置 `HttpOnly; SameSite=Lax; Path=/` 的会员会话 Cookie，生产 HTTPS 加 `Secure`；Cookie 生命周期不得长于 Java token 的有效期。响应只返回 `{authenticated:true, memberId}` 等非敏感元数据，不回传 token。
4. 商城收到成功响应后再加载 `/support` iframe。若已有 Cookie 属于另一会员，交换接口必须覆盖旧 Cookie 并切换 thread 命名空间；切换或退出时清除浏览器中的旧会员 thread 映射。

当前商城 `memberLogin` 还把密码写入 `uni` storage。本次接入应一并停止存密码，并清理已有的本地密码键；不能让客服接入依赖这个旧行为。BFF 的旧 `/api/session/login` 可保留供独立调试，但商城集成只用 token 交换。

### 5.2 状态接口与失效处理

新增 `GET /api/session/me`，由 BFF 调 Java 身份接口确认当前 Cookie 对应会员，返回最小身份信息；客服宿主加载前、刷新后和关键写操作前使用。现有 `sessionTokens()` 只检查 Cookie 是否存在，实际 Java/Agent 仍会校验 token；新接口可以让界面更早发现过期。

所有 BFF 状态变更接口统一要求严格的商城 `Origin`，辅以 Cookie `SameSite`、内容类型及请求体校验。不能仅靠当前“有 Origin 才比较”的 `assertSameOrigin`。流式聊天接口应透传上游 401、409、503 等状态，不把所有错误合并成“未登录”。

会话数据按 Java 会员 ID 在 Agent 侧命名空间隔离。现有 `_thread_key(user_id, thread_id)` 可继续使用，但 history、handoff、resume、请求人工均应使用同一规范的 thread ID 校验与会员绑定。管理员内部备注不返回顾客历史。

### 5.3 会话标识

首次打开时生成随机、不可猜测的 `threadId`（如 UUID），仅保存到当前会员专属的浏览器键中。对话历史在 Agent 数据库中持久化，本地只保存标识和非敏感界面偏好。重新登录其他会员时生成或恢复该会员自己的标识；不得复用前一会员的 thread。`threadId` 不是访问凭据，服务端仍必须以会员身份校验。

## 6. 对话与人工接管协议

### 6.1 Agent 对话

沿用 `POST /api/chat` 的 SSE 流、`GET /api/chat/history/{threadId}`、`GET /api/chat/handoff-status/{threadId}`、`POST /api/chat/resume`。Widget 负责流式渲染、历史加载、断线重试提示、退款/取消订单预览与显式确认。

前端不自动重发可能已经成功进入 Agent 的消息。SSE 中断后先刷新持久化历史，再允许用户明确重试；服务端可在后续迭代为消息增加客户端幂等 ID。所有售后写操作继续保留预览、有效期、确认和幂等键；不在聊天文本里把“确定”当成业务确认。

### 6.2 请求人工：新增能力

建议把 thread 状态扩展为 `agent → pending_human → human → agent`：

| 状态 | 顾客看到的提示 | Agent 回复 | 人工工作台动作 |
| --- | --- | --- | --- |
| `agent` | Agent 服务中 | 允许 | 可主动接管 |
| `pending_human` | 显示剩余等待时间，可取消等待 | 暂停新回复 | 显示待接管队列，可接管 |
| `human` | 人工客服服务中 | 禁止 | 当前负责人回复、转派、交还 Agent |

新增顾客端 `POST /api/chat/request-human`，入参 `{thread_id, reason?}`。BFF 持 Cookie 转发 Agent；Agent 用会员 ID 派生真实 thread 键，确认会话存在后原子更新状态、写入系统事件，并在工作台队列里标记请求时间与原因。重复请求返回同一待接管状态；人工已接管时返回 `human`。不能由浏览器自报内部真实 thread 键或指定管理员。

等待时限由 Agent 服务的 `HUMAN_HANDOFF_TIMEOUT_SECONDS` 配置，默认 120 秒。请求和状态接口在排队期间返回 UTC 截止时间 `expires_at`。重复提交和刷新页面均沿用本轮截止时间。顾客点击“取消等待”时向同一接口提交 `{thread_id, action: "cancel", expires_at}`。服务端在超时或取消时切回智能客服，并在会话内写入原因。后台定期清理无人打开的过期会话。工作台从待接管队列接入时也提交本轮截止时间，过期的接管操作会提示刷新。坐席已经接入的会话由坐席交还。

工作台通过 `/threads/{threadId}/takeover`、`/messages`、`/return-to-agent`、`/transfer` 接管、回复、交还和转派会话。等待时限从现有记录的 `updated_at` 起算，部署前已在排队的会话适用同一规则。

## 7. 代码与部署改动清单

| 模块 | 主要改动 |
| --- | --- |
| `apps/mall-app-web` | `SupportLauncher`/面板；H5 全局挂载；商品与订单入口；登录回跳；会话交换；会员切换与登出清理；停止存密码 |
| `apps/customer-widget-ts` | 接受安全校验后的上下文和 thread ID；中文界面；请求人工按钮与状态；可嵌入布局 |
| `apps/agent-bff-ts` | `/support` 宿主页面；构建时引入 Widget；`/api/session/exchange`、`/api/session/me`、`/api/chat/request-human`；严格同源检查与精确状态码 |
| `app/api/v1/chat.py` 及数据模型 | 会员限定请求人工、待接管状态、系统消息、状态查询；并发接管约束 |
| `apps/agent-desk-ts` | 待接管队列、接管和交还状态、人工回复的顾客可见性 |
| `apps/mall-app-web` Nginx | `/support`、`/_next/*`、`/api/*` 反代；SSE 关闭缓冲并调长读取超时；SPA 回退最后匹配 |
| `docker-compose.yaml` | `mall_web` 依赖 `agent_bff` 健康；BFF 的 `PUBLIC_APP_ORIGIN` 改为商城入口；保留工作台独立管理员域/端口 |

Widget 当前只有源码组件和 `tsc` 产物，BFF 尚未安装或加载它。实施时需选择可重复的包构建方式：在仓库根构建上下文中将 `customer-widget-ts` 作为 BFF 的本地 workspace 依赖一起安装，或先发布受控内部包。Compose Dockerfile、锁文件和 CI 必须使用同一依赖布局，不能仅在本机用相对源码导入。

Nginx 路由优先级建议：`/api/`、`/_next/`、`/support` 明确代理，`/` 最后才回退到 uni-app 的 `index.html`。SSE 路由关闭 `proxy_buffering`，设置合理 `proxy_read_timeout`，转发原始 Host、协议与请求 ID；Cookie 的域和安全属性按浏览器看到的商城域名设置。支持页面需允许被商城同源 iframe 嵌入，同时限制其他来源的 frame，避免点击劫持。

## 8. 实施顺序与验收

### 阶段 A：基础接通

1. BFF 增加 Widget 宿主、受校验的 token 交换、状态接口；Nginx 代理 `/support` 和 `/api/*`，Compose 拉起 BFF。
2. 商城加全局入口与登录回跳，打通已登录会员打开面板、发消息、收 SSE、刷新恢复历史。
3. 验收：商城浏览器一次登录即可发起对话；未登录和过期 token 不可读取历史；不同会员的 thread 不互通；商城首页和结算流程正常。

### 阶段 B：业务上下文与人工闭环

1. 商品页与订单页传最小上下文；BFF/Java 重新校验订单归属，验证售后预览与明确确认。
2. 加入 `pending_human`、顾客请求人工、工作台待接管队列、人工回复与交还。
3. 验收：商品咨询能引用当前商品；订单咨询只读取本会员订单；待人工时 Agent 不抢答；两名客服不能同时接管；人工回复在顾客历史中可见；内部备注不可见。

### 阶段 C：稳定性与上线检查

1. 桌面 960 px 以上和移动窄屏检查悬浮层、软键盘、结算条及 iframe 滚动；检查慢 SSE、断线、刷新、切换会员和登出。
2. 运行 BFF/Widget/H5 构建与 API 集成检查；按真实反向代理入口验证 Cookie、Origin、SSE 不被缓冲。观察 401/409/503、会话接管耗时和失败 trace。
3. 先在测试环境发布并使用测试会员及管理员走通完整链路，再扩大到正式商城。

### 必须通过的安全验收

- 未登录不能进入客服会话；伪造或过期商城 token 不能换取 Cookie。
- A 会员无法通过猜测 B 的 thread ID 读取历史、状态、恢复确认或请求人工。
- 跨站请求无法交换 token 或触发聊天、售后确认；token、密码、附件密钥不出现在 URL、HTML、前端日志及第三方脚本中。
- 退款和取消订单均要求 Java 归属/状态校验、预览、有效确认和幂等键；人工内部备注不出现在顾客页面。

## 9. 决策与已知限制

推荐先做“同源 React 宿主 + Vue 悬浮面板”的 H5 方案，复用现有 Widget 业务逻辑。主要实施风险在商城 token 与 BFF Cookie 的衔接、Widget 的可重复打包、iframe 移动体验，以及待人工状态的数据库迁移；上面的阶段 A 和 B 都是上线所需工作，不能把只有悬浮按钮视为完成。

本文依据当前仓库代码与 `target.md` 撰写。IDE 提到的 `docs/satellite_v1_final_freeze_gate_2026-09-24.md` 在当前工作树中未找到；若它位于另一工作区或尚未保存，实施前应对照该冻结文档复核范围和发布门槛。
