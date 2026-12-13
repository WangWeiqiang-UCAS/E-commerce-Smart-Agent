<template>
  <header class="desktop-header">
    <div class="desktop-header__inner">
      <navigator class="desktop-brand" url="/pages/index/index" open-type="switchTab">
        <span class="desktop-brand__mark" aria-hidden="true">M</span>
        <span>Mall 商城</span>
      </navigator>
      <form class="desktop-search" role="search" @submit="submitSearch">
        <span class="yticon icon-sousuo" aria-hidden="true"></span>
        <input v-model="keyword" class="desktop-search__input" aria-label="搜索商品" placeholder="搜索商品名称"
          maxlength="80" confirm-type="search" @confirm="submitSearch" />
        <button form-type="submit">搜索</button>
      </form>
      <nav class="desktop-actions" aria-label="账户与购物">
        <navigator v-if="memberStore.hasLogin" url="/pages/user/user" open-type="switchTab" :class="{ active: active === 'account' }">我的账户</navigator>
        <navigator v-else url="/pages/public/login">登录 / 注册</navigator>
        <navigator v-if="memberStore.hasLogin" url="/pages/order/order" :class="{ active: active === 'order' }">我的订单</navigator>
        <navigator url="/pages/cart/cart" open-type="switchTab" :class="{ active: active === 'cart' }" class="desktop-cart-link">
          <span class="yticon icon-gouwuche" aria-hidden="true"></span> 购物车
        </navigator>
      </nav>
    </div>
    <nav class="desktop-nav" aria-label="商城导航">
      <navigator url="/pages/index/index" open-type="switchTab" :class="{ active: active === 'home' }">首页</navigator>
      <navigator url="/pages/category/category" open-type="switchTab" :class="{ active: active === 'category' }">商品分类</navigator>
      <navigator url="/pages/product/list" :class="{ active: active === 'product' }">全部商品</navigator>
      <navigator url="/pages/product/newProductList">新品上架</navigator>
      <navigator url="/pages/product/hotProductList">人气推荐</navigator>
      <navigator url="/pages/brand/list">品牌专区</navigator>
    </nav>
    <!-- #ifdef H5 -->
    <support-launcher placement="desktop" />
    <!-- #endif -->
  </header>
</template>

<script setup lang="ts">
import { ref, watch } from 'vue'
import { useMemberStore } from '@/stores/member'
import { useSearchStore } from '@/stores/search'
import SupportLauncher from '@/components/support/SupportLauncher.vue'

const props = defineProps<{
  active?: 'home' | 'category' | 'cart' | 'account' | 'order' | 'product'
  searchKeyword?: string
}>()
const memberStore = useMemberStore()
const searchStore = useSearchStore()
const keyword = ref('')
watch(() => props.searchKeyword, value => { keyword.value = value ?? '' }, { immediate: true })

function submitSearch() {
  const term = keyword.value.trim()
  if (term) searchStore.addKeyword(term)
  const url = term ? `/pages/product/list?keyword=${encodeURIComponent(term)}` : '/pages/product/list'
  if (props.searchKeyword !== undefined) uni.redirectTo({ url })
  else uni.navigateTo({ url })
}
</script>
