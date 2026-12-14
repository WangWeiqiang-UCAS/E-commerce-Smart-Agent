import "./desk.css";
import type { ReactNode } from "react";

export const metadata = { title: "商城客服工作台" };

export default function RootLayout({ children }: { children: ReactNode }) {
  return (
    <html lang="zh-CN">
      <body>{children}</body>
    </html>
  );
}
