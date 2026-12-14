<template>
  <view ref="launcher" class="support-launcher" :class="[`support-launcher--${placement}`, { 'support-launcher--open': open }]">
    <view v-if="open" class="support-panel" role="dialog" aria-label="商城客服">
      <view class="support-panel__head">
        <view class="support-panel__mark" aria-hidden="true"><text class="chat-icon"></text></view>
        <view class="support-panel__identity">
          <text class="support-panel__title">商城客服</text>
          <text class="support-panel__subtitle">{{ context.kind === 'product' ? '当前商品咨询' : context.kind === 'order' ? '当前订单咨询' : '购物咨询与售后服务' }}</text>
        </view>
        <button class="support-panel__close" aria-label="关闭客服" title="关闭客服" @click="close">×</button>
      </view>
      <iframe ref="frame" title="商城在线客服" src="/support" @load="sendInit"></iframe>
    </view>
    <button v-show="!open" class="support-launcher__button" :disabled="connecting" :aria-expanded="open" @click="toggle">
      <text class="chat-icon" aria-hidden="true"></text>{{ connecting ? '正在连接…' : '联系客服' }}
    </button>
  </view>
</template>

<script setup lang="ts">
import { onBeforeUnmount, onMounted, ref, toRaw, watch } from 'vue'
import { useMemberStore } from '@/stores/member'

const props = withDefaults(defineProps<{ placement?: 'desktop' | 'mobile' }>(), { placement: 'mobile' })

type Context =
  | { kind: 'general' }
  | { kind: 'product'; productId: number; skuId?: number; specLabel?: string; productName?: string }
  | { kind: 'order'; orderId: number; orderSn?: string; items: { orderItemId?: number; spec?: string; productId: number; productName: string; quantity: number }[] }

const memberStore = useMemberStore()
const open = ref(false)
const connecting = ref(false)
const launcher = ref<HTMLElement | { $el: HTMLElement }>()
const frame = ref<HTMLIFrameElement>()
const context = ref<Context>({ kind: 'general' })
const threadId = ref('')
const pendingKey = 'support:pending-context'

function isVisiblePlacement() {
  const root = launcher.value
  const element = root instanceof HTMLElement ? root : root?.$el
  return Boolean(element?.getClientRects().length)
}

function receiveSku(event: Event) {
  const next = (event as CustomEvent<Context>).detail
  if (context.value.kind !== 'product' || next.kind !== 'product' || next.productId !== context.value.productId) return
  context.value = next
  if (open.value) sendInit()
}

function receiveOpen(event: Event) {
  if (!isVisiblePlacement()) return
  const detail = (event as CustomEvent<Context>).detail
  if (!detail) return reopenAfterLogin()
  context.value = detail
  if (open.value) sendInit()
  else void openSupport()
}

function requestLogin() {
  uni.setStorageSync(pendingKey, JSON.stringify(context.value))
  if (getCurrentPages().slice(-1)[0]?.route !== 'pages/public/login') {
    uni.navigateTo({ url: '/pages/public/login' })
  }
}

async function openSupport() {
  if (connecting.value || open.value) return
  const token = String(uni.getStorageSync('token') || '').trim()
  if (!memberStore.hasLogin || !token) return requestLogin()

  connecting.value = true
  try {
    const response = await fetch('/api/session/exchange', {
      method: 'POST', credentials: 'same-origin',
      headers: { Authorization: /^Bearer\s/i.test(token) ? token : `Bearer ${token}`, 'Content-Type': 'application/json' },
      body: '{}',
    })
    if (token !== uni.getStorageSync('token')?.trim() || !memberStore.hasLogin) return
    if (response.status === 401) {
      memberStore.memberLogout()
      return requestLogin()
    }
    if (!response.ok) throw new Error('session exchange rejected')
    const session = await response.json() as { memberId?: number }
    if (!Number.isSafeInteger(session.memberId) || Number(session.memberId) <= 0) throw new Error('invalid member session')
    const memberId = String(session.memberId)
    const storageKey = `mall:support:thread:${memberId}`
    threadId.value = localStorage.getItem(storageKey) || `mall_${crypto.randomUUID().replaceAll('-', '')}`
    localStorage.setItem(storageKey, threadId.value)
    open.value = true
  } catch {
    uni.showToast({ title: '客服暂时不可用，请稍后重试', icon: 'none' })
  } finally {
    connecting.value = false
  }
}

function toggle() {
  if (open.value) close()
  else void openSupport()
}
function close() { open.value = false }
function sendInit() {
  const target = frame.value?.contentWindow
  if (!target || !open.value) return
  target.postMessage({ type: 'mall.support.init', version: 1, threadId: threadId.value, context: toRaw(context.value) }, window.location.origin)
}
function onMessage(event: MessageEvent) {
  if (event.origin !== window.location.origin || event.source !== frame.value?.contentWindow) return
  if (event.data?.type === 'mall.support.ready' && event.data?.version === 1) {
    sendInit()
  }
}
function reopenAfterLogin() {
  if (!memberStore.hasLogin || !isVisiblePlacement() || getCurrentPages().slice(-1)[0]?.route === 'pages/public/login') return
  const saved = uni.getStorageSync(pendingKey)
  if (!saved) return
  uni.removeStorageSync(pendingKey)
  try { context.value = JSON.parse(saved) as Context } catch { context.value = { kind: 'general' } }
  void openSupport()
}

watch(() => memberStore.hasLogin, loggedIn => { if (!loggedIn) close() })
onMounted(() => {
  window.addEventListener('mall:support:sku', receiveSku)
  window.addEventListener('mall:support:open', receiveOpen)
  window.addEventListener('message', onMessage)
  reopenAfterLogin()
})
onBeforeUnmount(() => {
  window.removeEventListener('mall:support:sku', receiveSku)
  window.removeEventListener('mall:support:open', receiveOpen)
  window.removeEventListener('message', onMessage)
})
</script>

<style lang="scss" scoped>
.support-launcher { position: fixed; right: 24px; bottom: 24px; z-index: 12000; }
.support-launcher__button { display: flex; gap: 7px; align-items: center; border: 0; border-radius: 24px; padding: 0 17px; height: 42px; color: #fff; background: #21524b; box-shadow: 0 4px 14px #123a342b; font-size: 14px; }
.support-launcher__button::after, .support-panel__close::after { border: 0; }
.support-panel { position: absolute; right: 0; bottom: 0; display: flex; flex-direction: column; width: min(412px, calc(100vw - 32px)); height: min(586px, calc(100vh - 48px)); height: min(586px, calc(100dvh - 48px)); overflow: hidden; border: 1px solid #ccd8d3; border-radius: 18px; background: #fff; box-shadow: 0 16px 54px #102c2936, 0 2px 8px #102c2914; }
.support-panel__head { flex: none; min-height: 74px; padding: 8px 16px; box-sizing: border-box; display: flex; gap: 12px; align-items: center; background: #21524b; color: white; }
.support-panel__mark { width: 38px; height: 38px; display: grid; place-items: center; background: #ffffff17; border: 1px solid #ffffff32; border-radius: 12px; }
.chat-icon { display: inline-grid; place-items: center; width: 18px; height: 14px; box-sizing: border-box; border: 1.5px solid currentColor; border-radius: 5px 5px 5px 1px; }
.chat-icon::before { content: ''; display: block; width: 7px; height: 2px; border-radius: 1px; background: currentColor; }
.support-panel__identity { display: grid; gap: 2px; }
.support-panel__title { font-size: 17px; font-weight: 650; line-height: 1.4; }
.support-panel__subtitle { font-size: 12px; color: #d1e5df; line-height: 1.4; }
.support-panel__close { display: grid; place-items: center; width: 36px; height: 36px; padding: 0; margin: 0 0 0 auto; background: transparent; color: white; font: 25px/1 Arial, sans-serif; border-radius: 50%; }
.support-panel__close:hover, .support-panel__close:focus-visible { background: #ffffff24; }
iframe { display: block; flex: 1; min-height: 0; width: 100%; border: 0; }
@media (max-width: 959px) { .support-launcher--open { right: 16px; bottom: calc(12px + env(safe-area-inset-bottom)); } }
@media (max-width: 959px) { .support-launcher:not(.support-launcher--open) { right: 16px; bottom: calc(84px + env(safe-area-inset-bottom)); } }
</style>
