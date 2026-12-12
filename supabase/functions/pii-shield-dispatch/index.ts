import "jsr:@supabase/functions-js/edge-runtime.d.ts";
import { createClient } from "npm:@supabase/supabase-js@2";
import postgres from "https://deno.land/x/postgresjs@v3.4.5/mod.js";

const STAGE_PENDING_PII = "PENDING_PII";
const MAX_WORKER_ATTEMPTS = 3;
const BASE_RETRY_DELAY_MS = 500;
const WORKER_TIMEOUT_MS = 10_000;

const dbUrl = (Deno.env.get("SUPABASE_DB_URL") ?? "").trim();
const sql = dbUrl ? postgres(dbUrl, { max: 2, prepare: false }) : null;

interface DispatchRequest {
  action?: "dispatch" | "dispatch_pending" | "status" | "ping_worker";
  dispatch_id?: string;
  case_id?: string;
  case_number?: string;
  doc_id?: string | null;
  trigger_source?: string;
  dry_run?: boolean;
  type?: string;
  table?: string;
  record?: Record<string, unknown>;
}

interface CaseRow {
  case_id: string;
  case_number: string;
  pipeline_stage: string;
  pii_audit_summary: Record<string, unknown> | null;
}

function jsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: {
      "Content-Type": "application/json; charset=utf-8",
      "Cache-Control": "no-store",
    },
  });
}

function timingSafeEqual(a: string, b: string): boolean {
  const enc = new TextEncoder();
  const ab = enc.encode(a);
  const bb = enc.encode(b);
  if (ab.length !== bb.length) {
    let diff = 1;
    for (let i = 0; i < ab.length; i++) {
      diff |= ab[i] ^ (bb[i % (bb.length || 1)] ?? 0);
    }
    return diff === 0;
  }
  let diff = 0;
  for (let i = 0; i < ab.length; i++) {
    diff |= ab[i] ^ bb[i];
  }
  return diff === 0;
}

async function sha256Hex(value: string): Promise<string> {
  const bytes = new TextEncoder().encode(value);
  const digest = await crypto.subtle.digest("SHA-256", bytes);
  return Array.from(new Uint8Array(digest))
    .map((b) => b.toString(16).padStart(2, "0"))
    .join("");
}

function getSecretKeys(): string[] {
  const raw = (Deno.env.get("SUPABASE_SECRET_KEYS") ?? "").trim();
  if (!raw) return [];
  try {
    const parsed = JSON.parse(raw) as Record<string, unknown>;
    return Object.values(parsed)
      .filter((v): v is string => typeof v === "string" && v.trim().length > 0)
      .map((v) => v.trim());
  } catch {
    return [];
  }
}

async function authorizeRequest(
  req: Request,
): Promise<{ ok: boolean; status: number; message: string; dispatchId?: string; tokenCaseId?: string }> {
  const dispatchId = (req.headers.get("x-dispatch-id") ?? "").trim();
  const dispatchToken = (req.headers.get("x-dispatch-token") ?? "").trim();

  if (dispatchId && dispatchToken) {
    if (!sql) {
      return { ok: false, status: 503, message: "Database connection unavailable for token verification." };
    }
    const uuidRe = /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i;
    if (!uuidRe.test(dispatchId)) {
      return { ok: false, status: 403, message: "Invalid x-dispatch-id format." };
    }
    const tokenHash = await sha256Hex(dispatchToken);
    const rows = await sql<{ case_id: string }[]>`
      UPDATE pii_shield_internal.dispatch_logs
         SET consumed_at = now()
       WHERE dispatch_id = ${dispatchId}::uuid
         AND token_hash = ${tokenHash}
         AND consumed_at IS NULL
         AND expires_at > now()
      RETURNING case_id::text AS case_id
    `;
    if (rows.length === 0) {
      return { ok: false, status: 403, message: "Invalid, expired, or already consumed dispatch token." };
    }
    return { ok: true, status: 200, message: "ok", dispatchId, tokenCaseId: rows[0].case_id };
  }

  const dispatchSecret = (Deno.env.get("PII_SHIELD_DISPATCH_SECRET") ?? "").trim();
  const serviceRoleKey = (Deno.env.get("SUPABASE_SERVICE_ROLE_KEY") ?? "").trim();
  const secretKeys = getSecretKeys();

  if (!dispatchSecret && !serviceRoleKey && secretKeys.length === 0) {
    return {
      ok: false,
      status: 503,
      message: "Dispatch authentication is not configured.",
    };
  }

  const headerSecret = (req.headers.get("x-dispatch-secret") ?? "").trim();
  if (headerSecret) {
    if (!dispatchSecret) {
      return {
        ok: false,
        status: 503,
        message: "PII_SHIELD_DISPATCH_SECRET is not configured in Edge Function secrets.",
      };
    }
    if (timingSafeEqual(headerSecret, dispatchSecret)) {
      return { ok: true, status: 200, message: "ok" };
    }
    return { ok: false, status: 403, message: "Invalid x-dispatch-secret." };
  }

  const apiKeyHeader = (req.headers.get("apikey") ?? "").trim();
  if (apiKeyHeader && secretKeys.some((k) => timingSafeEqual(apiKeyHeader, k))) {
    return { ok: true, status: 200, message: "ok" };
  }

  const authHeader = req.headers.get("authorization") ?? "";
  const match = /^Bearer\s+(.+)$/i.exec(authHeader.trim());
  if (!match) {
    return { ok: false, status: 401, message: "Missing authentication header." };
  }

  const bearer = match[1].trim();
  const validServiceRole = Boolean(serviceRoleKey && timingSafeEqual(bearer, serviceRoleKey));
  const validDispatchSecret = Boolean(dispatchSecret && timingSafeEqual(bearer, dispatchSecret));

  if (!validServiceRole && !validDispatchSecret) {
    return { ok: false, status: 403, message: "Invalid bearer token." };
  }
  return { ok: true, status: 200, message: "ok" };
}

function sleep(ms: number): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

async function callWorkerWithRetry(
  workerUrl: string,
  workerSecret: string,
  payload: Record<string, unknown>,
): Promise<{ ok: boolean; status: number; attempts: number; data: unknown; error?: string }> {
  const endpoint = `${workerUrl.replace(/\/+$/, "")}/dispatch`;
  let lastStatus = 0;
  let lastError = "Unknown dispatch error";
  let lastData: unknown = null;

  for (let attempt = 1; attempt <= MAX_WORKER_ATTEMPTS; attempt++) {
    try {
      const resp = await fetch(endpoint, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          "Authorization": `Bearer ${workerSecret}`,
        },
        body: JSON.stringify(payload),
        signal: AbortSignal.timeout(WORKER_TIMEOUT_MS),
      });
      lastStatus = resp.status;
      const text = await resp.text();
      try {
        lastData = text ? JSON.parse(text) : null;
      } catch {
        lastData = { raw: text };
      }

      if (resp.ok) {
        return { ok: true, status: resp.status, attempts: attempt, data: lastData };
      }

      if (resp.status >= 400 && resp.status < 500 && resp.status !== 429) {
        return {
          ok: false,
          status: resp.status,
          attempts: attempt,
          data: lastData,
          error: `Worker rejected request with HTTP ${resp.status}`,
        };
      }
      lastError = `Worker returned HTTP ${resp.status}`;
    } catch (err) {
      lastStatus = 502;
      lastError = err instanceof Error ? err.message : String(err);
    }

    if (attempt < MAX_WORKER_ATTEMPTS) {
      await sleep(BASE_RETRY_DELAY_MS * Math.pow(2, attempt - 1));
    }
  }

  return {
    ok: false,
    status: lastStatus || 502,
    attempts: MAX_WORKER_ATTEMPTS,
    data: lastData,
    error: lastError,
  };
}

async function recordDispatchAudit(
  supabase: ReturnType<typeof createClient>,
  row: CaseRow,
  auditPatch: Record<string, unknown>,
  dispatchId?: string,
): Promise<void> {
  const existing = row.pii_audit_summary && typeof row.pii_audit_summary === "object"
    ? row.pii_audit_summary
    : {};
  const merged = {
    ...existing,
    last_dispatch: {
      ...auditPatch,
      updated_at_utc: new Date().toISOString(),
    },
  };
  const { error } = await supabase
    .from("claims_cases")
    .update({ pii_audit_summary: merged })
    .eq("case_id", row.case_id);
  if (error) {
    console.error("Failed to persist dispatch audit summary:", error.message);
  }
  if (sql && dispatchId && typeof auditPatch.status === "string") {
    try {
      await sql`
        UPDATE pii_shield_internal.dispatch_logs
           SET dispatch_status = ${auditPatch.status}
         WHERE dispatch_id = ${dispatchId}::uuid
      `;
    } catch (err) {
      console.error("Failed to update dispatch_logs status:", err);
    }
  }
}

Deno.serve(async (req: Request) => {
  if (req.method !== "GET" && req.method !== "POST") {
    return jsonResponse({ error: "Method not allowed" }, 405);
  }

  const auth = await authorizeRequest(req);
  if (!auth.ok) {
    return jsonResponse({ error: auth.message }, auth.status);
  }

  const supabaseUrl = (Deno.env.get("SUPABASE_URL") ?? "").trim();
  const serviceRoleKey = (Deno.env.get("SUPABASE_SERVICE_ROLE_KEY") ?? "").trim();
  if (!supabaseUrl || !serviceRoleKey) {
    return jsonResponse({ error: "Missing SUPABASE_URL or SUPABASE_SERVICE_ROLE_KEY." }, 500);
  }

  const supabase = createClient(supabaseUrl, serviceRoleKey, {
    auth: { persistSession: false, autoRefreshToken: false },
  });

  const workerUrl = (Deno.env.get("PII_SHIELD_WORKER_URL") ?? "").trim();
  const workerSecret = (Deno.env.get("PII_SHIELD_WORKER_SECRET") ?? "").trim();

  let body: DispatchRequest = {};
  if (req.method === "POST") {
    try {
      const text = await req.text();
      body = text ? (JSON.parse(text) as DispatchRequest) : {};
    } catch {
      return jsonResponse({ error: "Invalid JSON request body." }, 400);
    }
  }

  const action = req.method === "GET" ? "status" : (body.action ?? "dispatch");

  if (action === "status") {
    const { data: pendingCases, error: casesErr } = await supabase
      .from("claims_cases")
      .select("case_id, case_number, pipeline_stage")
      .eq("pipeline_stage", STAGE_PENDING_PII);
    if (casesErr) {
      return jsonResponse({ error: casesErr.message }, 500);
    }
    const { count: pendingDocsCount, error: docsErr } = await supabase
      .from("claim_documents")
      .select("doc_id", { count: "exact", head: true })
      .eq("processing_status", STAGE_PENDING_PII);
    if (docsErr) {
      return jsonResponse({ error: docsErr.message }, 500);
    }
    return jsonResponse({
      status: "ok",
      worker_configured: Boolean(workerUrl && workerSecret),
      pending_cases_count: pendingCases?.length ?? 0,
      pending_docs_count: pendingDocsCount ?? 0,
      pending_cases: pendingCases ?? [],
    });
  }

  if (action === "ping_worker") {
    if (!workerUrl || !workerSecret) {
      return jsonResponse({
        status: "awaiting_worker_configuration",
        worker_configured: false,
        error: "Set PII_SHIELD_WORKER_URL and PII_SHIELD_WORKER_SECRET Edge Function secrets.",
      }, 503);
    }
    const base = workerUrl.replace(/\/+$/, "");
    let healthStatus = 0;
    let healthBody: unknown = null;
    try {
      const hResp = await fetch(`${base}/health`, { signal: AbortSignal.timeout(WORKER_TIMEOUT_MS) });
      healthStatus = hResp.status;
      healthBody = await hResp.json().catch(() => null);
    } catch (err) {
      return jsonResponse({
        status: "worker_unreachable",
        health_error: err instanceof Error ? err.message : String(err),
      }, 502);
    }
    const dispatchRes = await callWorkerWithRetry(workerUrl, workerSecret, {
      dry_run: true,
      trigger_source: "edge_ping_worker",
    });
    return jsonResponse({
      status: dispatchRes.ok ? "ok" : "worker_auth_or_dispatch_failed",
      health_status: healthStatus,
      health: healthBody,
      dispatch_status: dispatchRes.status,
      dispatch_attempts: dispatchRes.attempts,
      dispatch_response: dispatchRes.data,
      error: dispatchRes.error ?? null,
    }, dispatchRes.ok ? 200 : 502);
  }

  const record = body.record && typeof body.record === "object" ? body.record : undefined;
  const targetCaseId = auth.tokenCaseId ?? body.case_id ?? (typeof record?.case_id === "string" ? record.case_id : undefined);
  const targetCaseNumber = body.case_number ?? (typeof record?.case_number === "string" ? record.case_number : undefined);
  const triggerSource = body.trigger_source ?? (body.table ? `webhook:${body.table}:${body.type ?? "EVENT"}` : "edge_http");

  let query = supabase
    .from("claims_cases")
    .select("case_id, case_number, pipeline_stage, pii_audit_summary")
    .eq("pipeline_stage", STAGE_PENDING_PII);

  if (action !== "dispatch_pending") {
    if (!targetCaseId && !targetCaseNumber) {
      return jsonResponse({
        error: "Provide case_id, case_number, or action='dispatch_pending'.",
      }, 400);
    }
    if (targetCaseId) {
      query = query.eq("case_id", targetCaseId);
    } else if (targetCaseNumber) {
      query = query.eq("case_number", targetCaseNumber);
    }
  }

  const { data: matchedCases, error: fetchErr } = await query;
  if (fetchErr) {
    return jsonResponse({ error: fetchErr.message }, 500);
  }

  if (!matchedCases || matchedCases.length === 0) {
    return jsonResponse({
      status: "skipped",
      reason: `No matching case currently in pipeline_stage='${STAGE_PENDING_PII}'.`,
      case_id: targetCaseId ?? null,
      case_number: targetCaseNumber ?? null,
    }, 200);
  }

  if (!workerUrl || !workerSecret) {
    for (const row of matchedCases as CaseRow[]) {
      await recordDispatchAudit(supabase, row, {
        status: "WORKER_NOT_CONFIGURED",
        trigger_source: triggerSource,
      }, auth.dispatchId);
    }
    return jsonResponse({
      status: "awaiting_worker_configuration",
      error: "Set PII_SHIELD_WORKER_URL and PII_SHIELD_WORKER_SECRET Edge Function secrets.",
      pending_cases: matchedCases.map((c) => c.case_number),
    }, 503);
  }

  const dispatchResults = [];
  let anyFailure = false;

  for (const row of matchedCases as CaseRow[]) {
    const workerPayload = {
      case_id: row.case_id,
      case_number: row.case_number,
      doc_id: body.doc_id ?? null,
      dry_run: Boolean(body.dry_run),
      trigger_source: triggerSource,
    };

    const res = await callWorkerWithRetry(workerUrl, workerSecret, workerPayload);
    if (res.ok) {
      await recordDispatchAudit(supabase, row, {
        status: "DISPATCHED",
        attempts: res.attempts,
        trigger_source: triggerSource,
        worker_response: res.data,
      }, auth.dispatchId);
    } else {
      anyFailure = true;
      await recordDispatchAudit(supabase, row, {
        status: "DISPATCH_FAILED",
        attempts: res.attempts,
        http_status: res.status,
        error: res.error,
        trigger_source: triggerSource,
      }, auth.dispatchId);
    }

    dispatchResults.push({
      case_id: row.case_id,
      case_number: row.case_number,
      dispatched: res.ok,
      attempts: res.attempts,
      worker_status: res.status,
      worker_response: res.data,
      error: res.error ?? null,
    });
  }

  return jsonResponse(
    {
      status: anyFailure ? "partial_or_failed" : "dispatched",
      cases_dispatched: dispatchResults.length,
      results: dispatchResults,
    },
    anyFailure ? 502 : 202,
  );
});
