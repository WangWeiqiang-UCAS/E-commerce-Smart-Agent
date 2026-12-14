<script setup lang="ts">
import { onLaunch, onShow, onHide } from '@dcloudio/uni-app'

// H5 reuses the detail component on hash-only changes and skips onLoad.
// Recreate the page (including the support iframe) when its business ID changes.
function refreshChangedDetail(event: HashChangeEvent) {
  const previous = new URL(event.oldURL.split('#')[1] || '/', window.location.origin)
  const current = new URL(event.newURL.split('#')[1] || '/', window.location.origin)
  if (previous.pathname !== current.pathname) return
  const key = current.pathname === '/pages/order/orderDetail' ? 'orderId'
    : current.pathname === '/pages/product/product' ? 'id' : null
  if (key && previous.searchParams.get(key) !== current.searchParams.get(key)) {
    window.location.reload()
  }
}

onLaunch(() => {
  // #ifdef H5
  window.addEventListener('hashchange', refreshChangedDetail)
  // #endif
  console.log('App Launch')
})
onShow(() => {
  console.log('App Show')
})
onHide(() => {
  console.log('App Hide')
})
</script>

<style lang="scss">
// 字体图标
@use '@/styles/fonts.scss';
@use '@/styles/desktop.scss';

view,
navigator,
input,
scroll-view {
  box-sizing: border-box;
}

button::after {
  border: none;
}

swiper,
scroll-view {
  flex: 1;
  height: 100%;
  overflow: hidden;
}

image {
  width: 100%;
  height: 100%;
  vertical-align: middle;
}

// 一行省略
.clamp {
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
  display: block;
}

// 两行省略
.ellipsis {
  overflow: hidden;
  text-overflow: ellipsis;
  display: -webkit-box;
  -webkit-box-orient: vertical;
  line-clamp: 2;
  -webkit-line-clamp: 2;
}

// 边框样式（底部边框）
.b-b:after,
.b-t:after {
  position: absolute;
  z-index: 3;
  left: 0;
  right: 0;
  height: 0;
  content: '';
  transform: scaleY(0.5);
  border-bottom: 1px solid #e4e7ed;
}

.b-b:after {
  bottom: 0;
}

.b-t:after {
  top: 0;
}
</style>
