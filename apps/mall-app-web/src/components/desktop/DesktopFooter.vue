<template>
  <view class="desktop-footer">
    <view class="desktop-footer__inner">
      <view class="desktop-footer__brand">
        <text class="desktop-footer__mark">M</text>
        <view>
          <text class="desktop-footer__name">Mall 商城</text>
          <text class="desktop-footer__slogan">发现好物，轻松购物</text>
        </view>
      </view>
      <view class="desktop-footer__links">
        <text @click="switchTab('/pages/index/index')">商城首页</text>
        <text @click="switchTab('/pages/category/category')">全部分类</text>
        <text @click="navigate('/pages/brand/list')">品牌专区</text>
        <text @click="switchTab('/pages/cart/cart')">购物车</text>
      </view>
      <text class="desktop-footer__copyright">© {{ year }} Mall 商城</text>
    </view>
  </view>
</template>

<script setup lang="ts">
const year = new Date().getFullYear()
const switchTab = (url: string) => uni.switchTab({ url })
const navigate = (url: string) => uni.navigateTo({ url })
</script>

<style lang="scss" scoped>
.desktop-footer { display: none; }
</style>
