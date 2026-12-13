import { NextRequest } from "next/server";
import { z } from "zod";
import { assertSameOrigin, sessionTokens, unauthorized } from "@/lib/server-auth";
import { traceHeader, traceId, traceResponseHeaders } from "@/lib/trace";

const input = z.object({
  thread_id: z.string().regex(/^[A-Za-z0-9][A-Za-z0-9_-]{0,127}$/),
  reason: z.string().trim().max(500).optional(),
  action: z.enum(["request", "cancel"]).optional(),
  expires_at: z.string().datetime({ offset: true }).optional(),
});

export async function POST(request: NextRequest) {
  try {
    assertSameOrigin(request, { requireOrigin: true });
    const body = input.parse(await request.json());
    const id = traceId(request);
    const { commerce } = await sessionTokens();
    const response = await fetch(`${process.env.AGENT_RUNTIME_URL}/api/v1/chat/request-human`, {
      method: "POST",
      headers: {
        Authorization: `Bearer ${commerce}`,
        "X-Commerce-Access-Token": commerce,
        "X-BFF-Secret": process.env.BFF_TO_AGENT_SHARED_SECRET ?? "",
        "Content-Type": "application/json",
        [traceHeader]: id,
      },
      body: JSON.stringify(body), cache: "no-store",
    });
    return new Response(await response.text(), { status: response.status, headers: traceResponseHeaders(id) });
  } catch (error) {
    return error instanceof z.ZodError || error instanceof Error && error.message.includes("trace")
      ? Response.json({ error: "invalid_request" }, { status: 400 }) : unauthorized();
  }
}
