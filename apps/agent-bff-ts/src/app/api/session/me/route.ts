import { cookies } from "next/headers";
import { commerceCookie } from "@/lib/server-auth";

export async function GET() {
  const store = await cookies();
  const commerce = store.get(commerceCookie)?.value;
  if (!commerce) return Response.json({ authenticated: false }, { status: 401 });
  try {
    const response = await fetch(`${process.env.COMMERCE_API_URL}/agent/commerce/identity`, {
      headers: { Authorization: `Bearer ${commerce}` }, cache: "no-store", signal: AbortSignal.timeout(5000),
    });
    if (!response.ok) return Response.json({ authenticated: false }, { status: 401 });
    const body = await response.json();
    const memberId = body?.code === 200 ? body?.data?.memberId : undefined;
    if (!Number.isSafeInteger(memberId) || memberId <= 0) return Response.json({ authenticated: false }, { status: 401 });
    return Response.json({ authenticated: true, memberId }, { headers: { "Cache-Control": "no-store" } });
  } catch {
    return Response.json({ error: "authentication_unavailable" }, { status: 503 });
  }
}
