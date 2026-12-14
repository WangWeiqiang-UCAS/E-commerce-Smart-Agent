import { NextRequest } from "next/server";
import { z } from "zod";
import { assertSameOrigin, sessionTokens, unauthorized } from "@/lib/server-auth";
import { traceHeader, traceId, traceResponseHeaders } from "@/lib/trace";

const input = z.object({ threadId: z.string().regex(/^[A-Za-z0-9_-]{1,128}$/), actionToken: z.string().min(32), idempotencyKey: z.string().uuid(), previewHash: z.string().length(64), agentTraceId: z.string().uuid(), confirmedAt: z.string().datetime() });

export async function POST(request: NextRequest) {
  try {
    assertSameOrigin(request, { requireOrigin: true });
    const { commerce } = await sessionTokens();
    const body = input.parse(await request.json());
    const id = traceId(request, body.agentTraceId);
    const call = (method: "confirm" | "result") => fetch(
      `${process.env.COMMERCE_API_URL}/agent/commerce/actions/refund/${method}`,
      { method: "POST", headers: { Authorization: `Bearer ${commerce}`, "Content-Type": "application/json", [traceHeader]: id },
        body: JSON.stringify(body), cache: "no-store", signal: AbortSignal.timeout(12000) }
    );
    try {
      const confirmation = await call("confirm");
      if (confirmation.status < 500) return new Response(await confirmation.text(), {
        status: confirmation.status, headers: traceResponseHeaders(id)
      });
    } catch { /* Delivery is uncertain. Read the original result without another write. */ }
    const original = await call("result").then(r => r.json()).catch(() => null);
    if (original?.data?.status === "APPLICATION_CREATED") return Response.json(original);
    return Response.json({ error: "confirmation_unknown" }, { status: 503 });
  } catch (error) {
    return error instanceof z.ZodError || error instanceof Error && error.message.includes("trace") ? Response.json({ error: "invalid_request" }, { status: 400 }) : unauthorized();
  }
}
