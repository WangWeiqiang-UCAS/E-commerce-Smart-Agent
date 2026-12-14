"use client";

import { CustomerSupportWidget, type StorefrontContext } from "@ecommerce/customer-widget";
import { useEffect, useState } from "react";
import { z } from "zod";

const messageSchema = z.object({
  type: z.literal("mall.support.init"),
  version: z.literal(1),
  threadId: z.string().regex(/^[A-Za-z0-9][A-Za-z0-9_-]{0,127}$/),
  context: z.discriminatedUnion("kind", [
    z.object({ kind: z.literal("product"), productId: z.number().int().positive(), specLabel: z.string().max(500).optional(), skuId: z.number().int().positive().optional(), productName: z.string().max(300).optional() }),
    z.object({
      kind: z.literal("order"),
      orderId: z.number().int().positive(),
      orderSn: z.string().max(64).optional(),
      items: z.array(z.object({
        productId: z.number().int().positive(),
        orderItemId: z.number().int().positive().optional(),
        spec: z.string().max(500).optional(),
        productName: z.string().max(200),
        quantity: z.number().int().min(1).max(999),
      })).max(50),
    }),
    z.object({ kind: z.literal("general") }),
  ]),
});

export default function SupportHost() {
  const [init, setInit] = useState<{ threadId: string; context: StorefrontContext } | null>(null);

  useEffect(() => {
    const notifyReady = () => window.parent.postMessage({ type: "mall.support.ready", version: 1 }, window.location.origin);
    const receive = (event: MessageEvent) => {
      if (event.origin !== window.location.origin || event.source !== window.parent) return;
      const parsed = messageSchema.safeParse(event.data);
      if (!parsed.success) return;
      const { threadId, context } = parsed.data;
      setInit({ threadId, context });
    };
    window.addEventListener("message", receive);
    notifyReady();
    return () => window.removeEventListener("message", receive);
  }, []);

  if (!init) return <main className="support-wait" role="status">正在连接在线客服…</main>;
  return <main className="support-shell">
    <CustomerSupportWidget key={JSON.stringify([init.threadId, init.context])} threadId={init.threadId} context={init.context} />
  </main>;
}
