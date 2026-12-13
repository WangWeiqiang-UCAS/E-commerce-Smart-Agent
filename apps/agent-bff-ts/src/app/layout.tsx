import type { Metadata } from "next";
import "./support/support.css";

export const metadata: Metadata = {
  title: "商城在线客服",
  description: "商城智能客服",
};

export default function RootLayout({ children }: Readonly<{ children: React.ReactNode }>) {
  return <html lang="zh-CN"><body>{children}</body></html>;
}
