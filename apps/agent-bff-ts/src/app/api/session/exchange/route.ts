import { NextRequest } from "next/server";
import { cookies } from "next/headers";
import { assertSameOrigin, commerceCookie, sessionCookieOptions } from "@/lib/server-auth";

export async function POST(request: NextRequest) {
  try {
    assertSameOrigin(request, { requireOrigin: true });
    if (!request.headers.get("content-type")?.toLowerCase().startsWith("application/json")) {
      return Response.json({ error: "invalid_request" }, { status: 415 });
    }
    const authorization = request.headers.get("authorization") ?? "";
    const commerce = authorization.replace(/^Bearer\s+/i, "").trim();
    if (!commerce || commerce.length > 4096) return Response.json({ error: "unauthenticated" }, { status: 401 });

    const response = await fetch(`${process.env.COMMERCE_API_URL}/agent/commerce/identity`, {
      headers: { Authorization: `Bearer ${commerce}` },
      cache: "no-store",
      signal: AbortSignal.timeout(5000),
    });
    if (!response.ok) return Response.json({ error: "unauthenticated" }, { status: 401 });
    const body = await response.json();
    const memberId = body?.code === 200 ? body?.data?.memberId : undefined;
    if (!Number.isSafeInteger(memberId) || memberId <= 0) {
      return Response.json({ error: "unauthenticated" }, { status: 401 });
    }

    const store = await cookies();
    store.set(commerceCookie, commerce, sessionCookieOptions);
    return Response.json({ authenticated: true, memberId }, { headers: { "Cache-Control": "no-store" } });
  } catch {
    return Response.json({ error: "authentication_unavailable" }, { status: 503 });
  }
}
