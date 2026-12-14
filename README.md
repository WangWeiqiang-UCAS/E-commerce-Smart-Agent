# E-commerce Smart Agent · 商城客服实战教程

在这套项目里，你可以用两个浏览器窗口完成一次客服接待：顾客从商品页发起咨询、查询自己的订单，遇到需要人工核实的问题时转给坐席。坐席能看到此前的对话，回复顾客，处理完再交还智能客服。

**已有本地环境**：打开[商城](http://localhost:5173/)，用商城会员登录，从[练习一](#lesson-product)开始。**第一次运行**：从下面的环境准备开始。命令均在仓库根目录、Windows PowerShell 中执行。

## 运行截图

以下七张截图展示本地运行的[桌面商城](http://localhost:5173/)和[客服工作台](http://localhost:3001/)，点击可查看原图。订单页使用演示数据，截图中已隐藏收货人、手机号和地址。

### 商城首页

从右下角的 **联系客服** 可以直接提问。想咨询具体商品，也可以先点 **查看商品** 进入详情页。

[![商城首页展示商品分类、推荐手机、品牌专区和右下角的联系客服入口](docs/screenshots/storefront-home.png)](docs/screenshots/storefront-home.png)

### 商品详情与规格咨询

选中黑色 128G，点击 **咨询此商品客服**，问“这款手机多少钱？还有库存吗？” 右侧回复显示该规格标价 ¥2,999，可售 91 件。

[![小米 12 Pro 详情页和右侧客服对话同时显示黑色 128G 规格与价格](docs/screenshots/product-support.png)](docs/screenshots/product-support.png)

### 查询发货进度

从订单详情页点击 **咨询此订单客服**，直接问“这笔订单发货了吗？” 顾客不用再输入订单号，就能在右侧核对商品、实付金额和发货状态。

[![商城订单详情与客服订单卡片均显示等待发货，客服说明暂无物流单号](docs/screenshots/order-status.png)](docs/screenshots/order-status.png)

### 转人工客服

顾客在排队时补充问题，坐席接管后在同一个窗口回复。图中保留了人工回复、顾客致谢和接待结束的通知。

[![订单详情页右侧展示人工客服核实发货进度及顾客回复的会话记录](docs/screenshots/handoff.png)](docs/screenshots/handoff.png)

### 坐席工作台与人工接待

在另一个浏览器窗口打开[客服工作台](http://localhost:3001/)，使用[坐席账号](#准备两个角色)登录。下面两张图只展示本次演示创建的三条会话。

**接管前**，在左侧点 **待接入**，剩余等待时间最短的会话排在最前。也可以输入会话尾号或最新消息中的关键词来查找。选中会话后，在中间查看聊天记录，在右侧核对最近问题，再点 **接管会话**。

[![坐席工作台展示等待接入的会话、顾客关于发货进度的问题和接管按钮](docs/screenshots/desk-queue.png)](docs/screenshots/desk-queue.png)

**接管后**，在中间底部的 **回复顾客** 区域编辑内容，核对后点 **发送回复**，也可以按 `Ctrl + Enter` 或 `⌘ + Enter`。下图中坐席已保存内部备注，给顾客的回复仍是草稿。

右侧的 **内部备注** 仅坐席可见。展开 **转交会话** 可以选择其他坐席。接待结束后，点 **交还智能客服**。窄屏下点 **详情** 打开侧栏，点 **队列** 返回会话列表。

[![坐席接管后的聊天记录、待发送的回复、内部备注和交还智能客服按钮](docs/screenshots/desk-active.png)](docs/screenshots/desk-active.png)

### 预览退款

顾客说“颜色拍错了，帮我退一件”，核对草稿后可以查看商品规格、数量、退款金额和有效期。图中停在 **确认申请退款** 前，尚未提交申请。

[![华为 P20 订单详情与退款预览，申请数量为一件，预览金额为 3899 元](docs/screenshots/refund-preview.png)](docs/screenshots/refund-preview.png)

## 1. 启动本地教学环境

**从旧版升级**　全新 MySQL 数据卷会自动加载订单行迁移。已有数据卷请先备份并检查 `oms_agent_action` 和 `oms_order_return_apply` 两张表，仅在两表都缺少 `order_item_id` 时，在启动 MySQL 后执行一次下面的命令。不要清空数据卷。旧版退款预览需重新生成。

```powershell
Get-Content apps/commerce-java/document/sql/migrations/V20261213_01__refund_order_lines.sql | docker compose exec -T mall-mysql sh -c 'MYSQL_PWD="$MYSQL_PASSWORD" mysql -u"$MYSQL_USER" mall'
```

可在 `.env` 中分别把 `SUPPORT_CARDS_ENABLED`、`SUPPORT_REFUND_DRAFTS_ENABLED`、`SUPPORT_FOLLOWUPS_ENABLED` 设为 `false`，关闭卡片、对话退款草稿或人工补充消息。重新创建 `app` 容器使配置生效。详见[客服修复方案](docs/architecture/storefront_support_remediation.md)。

### 准备 Docker 和配置文件

启动 Docker Desktop，切换到 Linux 容器。在终端确认 Docker 服务与 Compose 可用，然后创建本地配置：

```powershell
docker version
docker compose version
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
```

`docker version` 应同时显示 Client 和 Server。打开根目录的 [配置模板](.env.example) 对照编辑本机的 `.env`。已有环境请沿用原有数据库密码和加密密钥。首次启动请替换模板中本地服务使用的占位值。

| 配置项 | 怎么填 |
| --- | --- |
| `OPENAI_BASE_URL`、`OPENAI_API_KEY`、`LLM_MODEL` | 填同一模型服务商的兼容 API 地址、Key 和该账号能调用的聊天模型 ID。模板中的地址和模型名是独立示例，需配成一组。DeepSeek 用户也使用这三个变量。模型应支持结构化输出来识别咨询类型。 |
| `COMMERCE_API_BASE_URL` | Compose 内使用 `http://commerce-java:8085`。浏览器访问商城时使用 `http://localhost:5173`。 |
| `POSTGRES_PASSWORD`、`MALL_MYSQL_ROOT_PASSWORD`、`MALL_MYSQL_PASSWORD` | 首次初始化数据库时设置各自的密码。MySQL 的商城样例数据在空数据卷启动时导入。 |
| `RABBITMQ_DEFAULT_USER`、`RABBITMQ_DEFAULT_PASS`、`RABBITMQ_URL` | 用户、密码与连接串要对应。使用随机十六进制密码可以直接放入连接串。 |
| `MINIO_ACCESS_KEY`、`MINIO_SECRET_KEY` | 设置本地对象存储凭据，商城用它保存售后凭证。 |
| `SECRET_KEY`、`COMMERCE_JWT_SECRET`、`BFF_SHARED_SECRET` | 分别设置独立随机值，用于坐席登录令牌、商城会员令牌、服务间身份校验。 |
| `FIELD_ENCRYPTION_KEY` | 填 Fernet 格式的密钥，用于加密坐席内部备注。保留此值才能在重启后读取已有备注。 |
| `HUMAN_HANDOFF_TIMEOUT_SECONDS` | 人工排队最长等待秒数，默认 `120`。政策检索用的 `EMBEDDING_*` 见[练习五](#lesson-policy)。 |

如果本机有 Python，可用下面两条命令生成配置值。第一条每次生成一个独立的随机值；第二条生成字段加密专用的密钥。把输出填入本机 `.env`，避免将密钥提交到仓库。

```powershell
python -c "import secrets; print(secrets.token_hex(64))"
python -c "import base64,secrets; print(base64.urlsafe_b64encode(secrets.token_bytes(32)).decode())"
```

### 启动并确认服务

```powershell
docker compose config --quiet
docker compose up -d --build
docker compose ps -a
Invoke-RestMethod http://localhost:8000/health
```

第一次启动需要下载镜像、编译前端和 Java 服务、导入商城数据。等 `mall_web`、`commerce_java`、`agent_bff`、`agent_desk` 显示 `healthy`，且最后一条命令返回 `status = healthy`，再登录。一次性迁移服务 `migrate` 显示 `Exited (0)` 表示迁移完成。

| 用途 | 地址 | 打开后看什么 |
| --- | --- | --- |
| 顾客操作 | [商城首页](http://localhost:5173/) | 桌面商城、商品详情、我的订单、联系客服 |
| 坐席操作 | [客服工作台](http://localhost:3001/) | 坐席登录、会话队列、人工回复 |
| 服务诊断 | [客服网关健康检查](http://localhost:3000/api/health) · [Agent 健康检查](http://localhost:8000/health) | 网关及运行时能否响应。模型是否能回复需通过实际对话验证。 |
| 商城接口调试 | [Java API 文档](http://localhost:8085/swagger-ui/index.html) | 会员、商品、订单等接口，受保护接口需要会员身份 |

### 准备两个角色

**顾客**使用商城登录页。随 `mall.sql` 导入的本地演示会员为 **`test` / `123456`**，适合练习已有订单。自己注册的会员有独立的订单记录。

**坐席**使用工作台登录页。工作台读取 Agent 数据库中的有效管理员账号。新建环境可以运行下面的命令创建本地教学坐席 `tutorial_agent`。命令仅在新建时显示随机密码。账号已存在时保留原密码。

```powershell
@'
import asyncio
import secrets
from sqlmodel import select
from app.core.database import async_session_maker
from app.models.support_operator import SupportOperator, pwd_context

async def main():
    async with async_session_maker() as session:
        username = "tutorial_agent"
        existing = (await session.exec(
            select(SupportOperator).where(SupportOperator.username == username)
        )).first()
        if existing:
            print("Account exists. Use the password set when it was created.")
            return
        password = secrets.token_urlsafe(18)
        session.add(SupportOperator(
            username=username, full_name="Tutorial Agent",
            email="tutorial-agent@example.test",
            password_hash=pwd_context.hash(password), is_active=True, is_admin=True,
        ))
        await session.commit()
        print("Desk username:", username)
        print("Desk password:", password)

asyncio.run(main())
'@ | docker compose exec -T app python -
```

<a id="lesson-product"></a>

## 2. 练习一 · 从商品页发起咨询

1. 用顾客账号进入[商城](http://localhost:5173/)，搜索“小米”或“华为”，打开一个商品详情页。
2. 点击 **咨询此商品客服**。如果此时尚未登录，先完成会员登录，页面会返回并打开客服窗口。
3. 输入 **“这件商品叫什么？价格是多少？”** 并发送。对照右侧购买区或商品规格核对回复。不同规格可以有不同价格。
4. 点击聊天框下方的 **查商品**，输入一个关键词，查询后点 **查看规格**。点 **返回对话** 继续聊天。

**观察点**：商品详情页会把商品和已选规格交给客服。试着从黑色 128G 追问“那黑色 256GB 呢？”，对照商城核验两种规格的标价和可售库存。首页右下角的 **联系客服** 打开通用咨询，适合从零开始查商品或订单。在同一浏览器用同一会员重新打开客服，可以查看已有会话记录。

## 3. 练习二 · 查订单和物流

先打开 **我的订单**，记下属于该会员的订单号，再从首页打开通用客服。按下面的顺序提问：

| 发送给客服 | 应看到的结果 |
| --- | --- |
| `查询订单` | 有多笔订单时列出最近最多三笔，带状态、商品和金额；只有一笔时直接显示详情。新会员没有订单时会收到空结果提示。 |
| 从列表复制一个完整订单号，单独发送 | 只显示该笔订单。查不到时会提示核对单号。 |
| 在 **我的订单 → 查看详情** 点击 **咨询此订单客服**，发送“这笔订单的物流单号是什么？” | 按当前订单查询。已有运单时显示运单信息，待发货且没有运单时明确说明。 |

例如，演示会员的一笔订单可以显示为：

```text
订单 202301100100000003 · 等待发货
华为 HUAWEI P20 × 1
订单金额 ¥3,899.00
商品正在等待发货，暂无物流单号。
```

以本机商城订单详情为核对依据。金额取自商城订单记录；客服直接把状态码转换为“等待付款”“等待发货”“等待收货”等文字。重新提问会按当前数据生成回复，历史消息保留当时的结果。

## 4. 练习三 · 在两个窗口完成人工接待

先在第二个窗口登录[客服工作台](http://localhost:3001/)，再从顾客窗口发起请求，这样有足够时间接管。

| 步骤 | 顾客窗口 | 坐席工作台 |
| --- | --- | --- |
| 1. 排队 | 点击 **转人工客服**，看到剩余等待时间和 **取消等待**。 | 在 **会话队列** 找到标记为 **等待接入** 的会话，必要时点 **刷新**。 |
| 2. 接管 | 等待状态变为 **人工客服已接入**。 | 选中会话，阅读历史，点 **接管会话**。 |
| 3. 回复 | 在原聊天窗口接收人工回复。 | 在 **回复顾客** 写“您好，我来帮您核对这笔订单。”，点 **发送回复**。**内部备注** 仅供坐席记录。 |
| 4. 交还 | 恢复智能客服输入框，可以继续发送“查询订单”。 | 点 **交还智能客服**。 |

顾客端通过轮询接收坐席状态和回复，可能需等几秒。排队期间可以补充问题，倒计时不会重置。接入后双方可以继续发消息，交还后由智能客服回答。坐席退出后，最近一次在线记录过期时会提示无人在线。无法确认在线状态时，系统仍允许限时排队。

坐席工作台会显示已等待时间和剩余时间。坐席都在接待时，顾客可以继续排队并补充说明。若已确认无人在线，智能客服会继续接待。首次启动或无法确认在线状态时，系统会限时等待。

**再做一次无人接入练习**：顾客重新点“转人工客服”，坐席保持在队列页。默认两分钟后，顾客会看到超时说明并恢复智能客服。刷新页面会沿用原倒计时，关闭窗口后服务端也会清理超时请求。再排队一次，点击“取消等待”，可以验证主动退出。

## 5. 练习四 · 在订单上下文中预览售后

1. 在商城打开一笔教学订单的详情，点 **咨询此订单客服 → 订单服务**。
2. 在 **申请退款** 区域核对界面显示的商品和数量，填写原因，点 **预览退款**。多商品订单要明确选择订单行，购买多件时需填写本次退款数量。也可以在订单咨询中发送“颜色拍错了，帮我退一件”，核对草稿后点 **核对并预览**。
3. 对符合条件的订单，检查预计退款金额和预览有效期。**只体验流程时，到预览即可**。点击 **确认申请退款** 会在 Java 商城创建售后申请，实际退款进度由商城售后流程决定。
4. 待付款订单还可体验 **预览取消订单**。点击 **确认取消订单** 会改变订单状态。需要训练确认操作时，使用专门的演练订单。

创建售后申请后，可在该面板补充最多三份凭证。支持 JPG、PNG、PDF，每份上限 5 MiB。纯文字咨询与订单服务面板各有用途：聊天适合询问，面板负责展示写操作的预览和确认。[售后流程设计](docs/architecture/after-sales-guardrails.md)

<a id="lesson-policy"></a>

## 6. 练习五 · 让客服引用自己的商城政策

商品和订单从 Java 商城读取。回答“退货运费由谁承担”这类规则问题，需要先把有效政策导入知识库。**聊天模型调用成功，只能证明聊天接口可用**；政策导入和检索还需要能生成向量的 `/embeddings` 接口。

1. 在 `.env` 配置 `EMBEDDING_MODEL` 和 `EMBEDDING_DIM`。项目初始迁移创建了 1024 维向量列，首次练习请选择支持输出 1024 维的模型并保留 `EMBEDDING_DIM=1024`。已有知识库应沿用导入时的模型和维度。
2. 如果向量服务和聊天服务共用地址、密钥，保留 `EMBEDDING_BASE_URL` 和 `EMBEDDING_API_KEY` 为空。使用独立向量服务时，两项一起填写。保存后运行 `docker compose up -d --no-deps --force-recreate app`。
3. 首次创建本地 `data` 目录，将一份有明确版本的测试政策放在其下，例如 `data/returns.md`。文件中写入要验证的条款。脚本扫描目录第一层的 Markdown、TXT 和 PDF。下面的命令将该目录只读挂入一次性容器：

```powershell
New-Item -ItemType Directory -Force data | Out-Null
# 将政策文件放入 data 后运行
docker compose run --rm --no-deps -v "${PWD}/data:/app/data:ro" app python -m scripts.etl_policy --version tutorial-v1
```

4. 逐个核对输出中扫描到的文件数和每个文件的 `[Done]` 或 `[Error]`。脚本会按同名来源替换旧版本。回到客服窗口，问一个文件里能找到答案的问题，核对回答、来源文件、版本和片段引用。若当前聊天服务的 `/embeddings` 返回 `404`，先配置可用的向量服务，再导入政策。

## 7. 顺着一条消息读源码

以“查询订单”为例，先在页面确认结果，再沿调用链读这五处代码：

| 顺序 | 发生了什么 | 源码入口 |
| --- | --- | --- |
| 1 | 商城为已登录会员换取同源客服会话，把当前商品或订单上下文发给嵌入的聊天窗口。 | [商城客服入口](apps/mall-app-web/src/components/support/SupportLauncher.vue) |
| 2 | 顾客发送问题，Widget 调用同源 `POST /api/chat`。BFF 从服务端会话取得会员凭据，将请求转发给 Agent。 | [聊天界面](apps/customer-widget-ts/src/widget.tsx) · [网关路由](apps/agent-bff-ts/src/app/api/chat/route.ts) |
| 3 | FastAPI 根据会员与会话标识加载状态；LangGraph 路由到订单、导购、政策或售后节点。 | [聊天接口](app/api/v1/chat.py) · [工作流](app/graph/workflow.py) · [业务节点](app/graph/nodes.py) |
| 4 | 订单节点通过受限客户端查询 Java 商城，沿用当前会员身份。Java 持有订单、库存、支付及售后的业务记录。 | [商城客户端](app/services/commerce_client.py) · [接口契约](packages/api-contracts/agent-commerce.openapi.yaml) · [订单回复格式](app/graph/order_reply.py) |
| 5 | 回复通过 SSE 送达，聊天记录保存在 PostgreSQL，工作流检查点保存在 Redis。坐席通过工作台接管同一会话。 | [人工接待逻辑](app/services/handoff.py) · [坐席界面](apps/agent-desk-ts/src/app/page.tsx) |

客服运行时代码位于根目录 `app/`。商城后端位于 `apps/commerce-java/`，基于开源项目 `macrozheng/mall`；商城前端位于 `apps/mall-app-web/`。售后等领域事件经商城 outbox 和 RabbitMQ 进入 Agent inbox，消费者按事件 ID 去重。[系统架构](docs/architecture/target-architecture.md) · [商城客服集成设计](docs/architecture/storefront_customer_support_integration.md) · [上游版本与许可证](third_party/UPSTREAMS.md)

## 8. 常见问题与日常命令

| 现象 | 先查哪里 | 处理方法 |
| --- | --- | --- |
| Docker Desktop 提示未检测到虚拟化 | `docker version` 是否能看到 Server | 在 Windows 任务管理器的“性能 → CPU”查看虚拟化状态。按本机环境启用硬件虚拟化及 Docker Desktop 所用的 WSL 2 或 Hyper-V 后端，再启动 Docker。 |
| 构建时 `auth.docker.io/token` 超时 | 单独运行 `docker pull python:3.12-slim` | 先检查 Docker Desktop 的代理、DNS 和网络能否访问 Docker Hub，再重新构建。 |
| 打开 8085 出现 401，或 `/api/session/exchange` 返回 401 | 确认从 5173 打开商城，并使用商城会员登录 | 退出后重新登录，再打开客服。坐席账号在 3001 使用。 |
| 已配置 Key，客服仍提示暂时无法回复 | `docker compose logs --tail 100 app agent_bff` | 根据异常定位。模型接口 401 时核对 Key 和地址；`unknown command 'JSON.SET'` 指向 Redis 能力，应使用 Compose 配置的 Redis 8.2，包含 JSON 和 Search。 |
| 商品可以回答，政策无法检索 | 查看 `/embeddings` 状态、导入日志和政策版本 | 按练习五核对向量服务、维度和已导入的有效文档。 |
| 坐席看不到接管按钮 | 核对工作台账号、队列状态与等待截止时间 | 选中对应会话并刷新。已超时或取消时，顾客可重新发起转人工。 |

常用 PowerShell 命令：

```powershell
# 修改聊天模型、Key 或排队时长后，让 Agent 重新读取 .env
docker compose up -d --no-deps --force-recreate app

# 修改 Vue 商城后重建商城前端；修改 React 客服组件后重建其宿主 BFF
docker compose up -d --build mall_web
docker compose up -d --build agent_bff

# 查看日志；暂停或继续本地教学环境
docker compose logs --tail 80 app agent_bff commerce_java
docker compose stop
docker compose start
```

开发者可在安装 Python 3.12 和 Poetry 后运行针对客服流程的测试。完整 CI 还包括 Java 接口测试、前端构建及离线评估。[CI 配置](.github/workflows/ci.yml) · [评估用例](evals/README.md) · [部署与运维](deploy/README.md)

```powershell
poetry install --with dev
# 将聊天单元测试与正在运行的商城限流计数隔离。专门的限流测试会自行启用限流。
poetry run python -c "import os,sys,pytest; os.environ['RATE_LIMIT_ENABLED']='false'; sys.exit(pytest.main(sys.argv[1:]))" -q test/test_agent_workflow.py test/test_chat_stream_persistence.py test/test_human_handoff.py test/test_policy_citations.py
```
