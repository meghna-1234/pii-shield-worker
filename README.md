# PII Shield — Supabase Bridge (Local Implementation)

This folder integrates `Shreya255-code/EPAM-COE-Squad-2-PII-Shield` (`squad2_pii`) with Supabase project `vshjpyqzdccdncdrclvf` (`AI_Prior_Authorization`) using **Option B** (Supabase Edge Function + `pg_net` trigger bridge calling the full Python `squad2_pii` worker).

> **Note:** Nothing in this folder has been deployed or applied to the live Supabase project `vshjpyqzdccdncdrclvf`.

## Directory Layout

- `python-worker/` — Full unmodified `squad2_pii` package (`pii_shield.py`, `ner_layer.py`, `db_runner.py`, `eval/recall_eval.py`, `tests/test_pii_shield.py`) plus:
  - `squad2_pii/server.py` — Authenticated HTTP worker wrapping `db_runner` & `pii_shield` with constant-time Bearer auth, private bucket downloads (`processed-previews` + `raw-medical-docs`), exponential-backoff retries, per-case locking, and `FAILED` status recording on unrecoverable errors.
  - `tests/test_worker_server.py` — Unit & HTTP integration tests for the worker wrapper.
  - `Dockerfile` & `requirements.txt` — Containerized deployment setup including `Pillow`, `spaCy` (`en_core_web_sm`), and `tesseract-ocr`.
- `supabase/functions/pii-shield-dispatch/` — Deno/TypeScript Supabase Edge Function (`index.ts`, `deno.json`) that validates `x-dispatch-secret` or `service_role` Bearer auth, verifies the target case is in `pipeline_stage = 'PENDING_PII'`, calls the Python worker `/dispatch` endpoint with retries, and records dispatch audit metadata on `claims_cases.pii_audit_summary`.
- `supabase/migrations/20261212000000_pii_shield_dispatch_bridge.sql` — SQL migration (unapplied) creating `pg_net` extension, `pii_shield_internal` schema/logs, covering indexes, and `trg_dispatch_pii_shield` / `trg_dispatch_pii_shield_on_doc` triggers.

## 1. Local Python Setup & Unit Tests

```bash
cd pii-shield-supabase/python-worker

# Optional: create a virtual environment and install dependencies
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m spacy download en_core_web_sm

# Run all existing PII Shield tests + HTTP worker tests
python3 -m unittest discover -s tests -v

# Run recall evaluation benchmark
python3 -m eval.recall_eval
```

## 2. Run the Python Worker Locally

```bash
cd pii-shield-supabase/python-worker
cp .env.example .env
# Edit .env with your SUPABASE_SERVICE_KEY and PII_SHIELD_WORKER_SECRET

python3 -m squad2_pii.server
```

Verify health & direct local masking (no live Supabase DB writes):

```bash
curl -s http://localhost:8080/health | jq

curl -s -X POST http://localhost:8080/shield \
  -H "Authorization: Bearer $PII_SHIELD_WORKER_SECRET" \
  -H "Content-Type: application/json" \
  -d '{
    "document_id": "DOC-LOCAL-1",
    "pages": [{"page_number": 1, "text": "Patient: Sunita Sharma\nMobile: 9876543210\nDiagnosis: Cataract"}]
  }' | jq
```

To test against Supabase in dry-run mode (reads `PENDING_PII` cases without writing changes):

```bash
curl -s -X POST http://localhost:8080/run-sync \
  -H "Authorization: Bearer $PII_SHIELD_WORKER_SECRET" \
  -H "Content-Type: application/json" \
  -d '{"dry_run": true}' | jq
```

## 3. Local Edge Function Testing (with Supabase CLI + Deno)

If you have the Supabase CLI installed:

```bash
cd pii-shield-supabase
# Put secrets in .env.local (PII_SHIELD_DISPATCH_SECRET, PII_SHIELD_WORKER_URL, PII_SHIELD_WORKER_SECRET, SUPABASE_URL, SUPABASE_SERVICE_ROLE_KEY)
supabase functions serve pii-shield-dispatch --no-verify-jwt --env-file .env.local
```

Then invoke locally:

```bash
# Status check
curl -s http://127.0.0.1:54321/functions/v1/pii-shield-dispatch \
  -H "x-dispatch-secret: $PII_SHIELD_DISPATCH_SECRET" | jq

# Trigger pending cases
curl -s -X POST http://127.0.0.1:54321/functions/v1/pii-shield-dispatch \
  -H "Content-Type: application/json" \
  -H "x-dispatch-secret: $PII_SHIELD_DISPATCH_SECRET" \
  -d '{"action": "dispatch_pending"}' | jq
```

## 4. Production Deployment Checklist (Only When Ready & Approved)

1. Host `python-worker/` (e.g., Cloud Run / Azure Container Apps using `Dockerfile`) with `SUPABASE_URL`, `SUPABASE_SERVICE_KEY`, `PII_SHIELD_WORKER_SECRET`, and optionally `PII_VERIFY_IMAGES=1`.
2. Set Edge Function secrets on project `vshjpyqzdccdncdrclvf`:
   - `PII_SHIELD_WORKER_URL`
   - `PII_SHIELD_WORKER_SECRET`
   - `PII_SHIELD_DISPATCH_SECRET`
3. Deploy `pii-shield-dispatch` with `verify_jwt: false` (it validates `x-dispatch-secret` / `service_role` Bearer inside the handler).
4. Add Vault secrets (`project_url` and `pii_shield_dispatch_secret`) and apply `supabase/migrations/20261212000000_pii_shield_dispatch_bridge.sql`.
