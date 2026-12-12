-- ============================================================================
-- PII Shield Dispatch Bridge Migration (Local Review Only — Not Applied)
-- Target Supabase Project: vshjpyqzdccdncdrclvf (AI_Prior_Authorization)
--
-- Prerequisites in Supabase Vault BEFORE enabling triggers in production:
--   1. Store your project API URL in Vault:
--        SELECT vault.create_secret(
--          'https://vshjpyqzdccdncdrclvf.supabase.co',
--          'project_url',
--          'Supabase API base URL'
--        );
--   2. Store the shared dispatch secret in Vault (must match Edge Function
--      secret PII_SHIELD_DISPATCH_SECRET):
--        SELECT vault.create_secret(
--          '<STRONG_RANDOM_SECRET>',
--          'pii_shield_dispatch_secret',
--          'Shared secret for pg_net -> pii-shield-dispatch Edge Function'
--        );
-- ============================================================================

CREATE EXTENSION IF NOT EXISTS pg_net;

-- Private, unexposed schema (never exposed via PostgREST Data API).
CREATE SCHEMA IF NOT EXISTS pii_shield_internal;
REVOKE ALL ON SCHEMA pii_shield_internal FROM PUBLIC;

CREATE TABLE IF NOT EXISTS pii_shield_internal.dispatch_logs (
  dispatch_id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
  case_id uuid NOT NULL,
  case_number text NOT NULL,
  doc_id uuid,
  trigger_source text NOT NULL,
  dispatch_status text NOT NULL DEFAULT 'QUEUED',
  pg_net_request_id bigint,
  pg_txid bigint DEFAULT pg_catalog.txid_current(),
  created_at timestamptz NOT NULL DEFAULT now()
);

ALTER TABLE pii_shield_internal.dispatch_logs ENABLE ROW LEVEL SECURITY;

CREATE INDEX IF NOT EXISTS idx_pii_dispatch_logs_case_created
  ON pii_shield_internal.dispatch_logs (case_id, created_at DESC);

-- Covering indexes for PII Shield queries on claims_cases and claim_documents.
CREATE INDEX IF NOT EXISTS idx_claims_cases_pipeline_stage
  ON public.claims_cases (pipeline_stage);

CREATE INDEX IF NOT EXISTS idx_claim_documents_case_status
  ON public.claim_documents (case_id, processing_status);

-- Helper to fetch Vault secrets safely with fixed search_path.
CREATE OR REPLACE FUNCTION pii_shield_internal.get_vault_secret(secret_name text)
RETURNS text
LANGUAGE plpgsql
SECURITY DEFINER
SET search_path = ''
AS $$
DECLARE
  v_secret text;
BEGIN
  SELECT decrypted_secret INTO v_secret
  FROM vault.decrypted_secrets
  WHERE name = secret_name
  LIMIT 1;
  RETURN v_secret;
END;
$$;

REVOKE ALL ON FUNCTION pii_shield_internal.get_vault_secret(text) FROM PUBLIC;

-- Trigger function: asynchronously invokes Edge Function `pii-shield-dispatch`
-- via pg_net whenever a case (or a ready document on a PENDING_PII case)
-- transitions to PENDING_PII.
CREATE OR REPLACE FUNCTION pii_shield_internal.dispatch_pii_shield()
RETURNS trigger
LANGUAGE plpgsql
SECURITY DEFINER
SET search_path = ''
AS $$
DECLARE
  v_case_id uuid;
  v_case_number text;
  v_doc_id uuid := NULL;
  v_base_url text;
  v_dispatch_secret text;
  v_req_id bigint;
BEGIN
  IF TG_TABLE_NAME = 'claims_cases' THEN
    IF NEW.pipeline_stage IS DISTINCT FROM 'PENDING_PII' THEN
      RETURN NEW;
    END IF;
    IF TG_OP = 'UPDATE' AND OLD.pipeline_stage = 'PENDING_PII' THEN
      RETURN NEW;
    END IF;
    v_case_id := NEW.case_id;
    v_case_number := NEW.case_number;
  ELSIF TG_TABLE_NAME = 'claim_documents' THEN
    IF NEW.processing_status IS DISTINCT FROM 'PENDING_PII' OR NEW.raw_ocr_json IS NULL THEN
      RETURN NEW;
    END IF;
    IF TG_OP = 'UPDATE' AND OLD.processing_status = 'PENDING_PII' THEN
      RETURN NEW;
    END IF;
    SELECT c.case_id, c.case_number
      INTO v_case_id, v_case_number
      FROM public.claims_cases c
     WHERE c.case_id = NEW.case_id
       AND c.pipeline_stage = 'PENDING_PII'
     LIMIT 1;
    IF v_case_id IS NULL THEN
      RETURN NEW;
    END IF;
    v_doc_id := NEW.doc_id;
  ELSE
    RETURN NEW;
  END IF;

  v_base_url := pii_shield_internal.get_vault_secret('project_url');
  v_dispatch_secret := pii_shield_internal.get_vault_secret('pii_shield_dispatch_secret');

  -- Duplicate prevention: avoid firing multiple pg_net calls for the same case
  -- within the same transaction or within a 3-second doc-burst window.
  IF EXISTS (
    SELECT 1
      FROM pii_shield_internal.dispatch_logs dl
     WHERE dl.case_id = v_case_id
       AND dl.dispatch_status = 'QUEUED'
       AND (
         dl.pg_txid = pg_catalog.txid_current()
         OR (TG_TABLE_NAME = 'claim_documents' AND dl.created_at > now() - interval '3 seconds')
       )
  ) THEN
    INSERT INTO pii_shield_internal.dispatch_logs (
      case_id, case_number, doc_id, trigger_source, dispatch_status
    ) VALUES (
      v_case_id, v_case_number, v_doc_id, TG_TABLE_NAME || ':' || TG_OP, 'COALESCED_DUPLICATE'
    );
    RETURN NEW;
  END IF;

  IF v_base_url IS NULL OR v_base_url = '' OR v_dispatch_secret IS NULL OR v_dispatch_secret = '' THEN
    INSERT INTO pii_shield_internal.dispatch_logs (
      case_id, case_number, doc_id, trigger_source, dispatch_status
    ) VALUES (
      v_case_id, v_case_number, v_doc_id, TG_TABLE_NAME || ':' || TG_OP, 'SKIPPED_MISSING_VAULT_SECRET'
    );
    RETURN NEW;
  END IF;

  SELECT net.http_post(
    url := v_base_url || '/functions/v1/pii-shield-dispatch',
    body := jsonb_build_object(
      'case_id', v_case_id,
      'case_number', v_case_number,
      'doc_id', v_doc_id,
      'trigger_source', TG_TABLE_NAME || ':' || TG_OP
    ),
    params := '{}'::jsonb,
    headers := jsonb_build_object(
      'Content-Type', 'application/json',
      'x-dispatch-secret', v_dispatch_secret
    ),
    timeout_milliseconds := 5000
  ) INTO v_req_id;

  INSERT INTO pii_shield_internal.dispatch_logs (
    case_id, case_number, doc_id, trigger_source, dispatch_status, pg_net_request_id
  ) VALUES (
    v_case_id, v_case_number, v_doc_id, TG_TABLE_NAME || ':' || TG_OP, 'QUEUED', v_req_id
  );

  RETURN NEW;
END;
$$;

REVOKE ALL ON FUNCTION pii_shield_internal.dispatch_pii_shield() FROM PUBLIC;

DROP TRIGGER IF EXISTS trg_dispatch_pii_shield ON public.claims_cases;
CREATE TRIGGER trg_dispatch_pii_shield
  AFTER INSERT OR UPDATE OF pipeline_stage
  ON public.claims_cases
  FOR EACH ROW
  EXECUTE FUNCTION pii_shield_internal.dispatch_pii_shield();

DROP TRIGGER IF EXISTS trg_dispatch_pii_shield_on_doc ON public.claim_documents;
CREATE TRIGGER trg_dispatch_pii_shield_on_doc
  AFTER INSERT OR UPDATE OF processing_status
  ON public.claim_documents
  FOR EACH ROW
  EXECUTE FUNCTION pii_shield_internal.dispatch_pii_shield();

-- ============================================================================
-- Security Advisory Note (Optional — Review Before Running):
-- Enabling RLS on public tables without policies blocks anon/authenticated API
-- access (service_role bypasses RLS). Uncomment and add role policies as needed:
--
-- ALTER TABLE public.claims_cases ENABLE ROW LEVEL SECURITY;
-- ALTER TABLE public.claim_documents ENABLE ROW LEVEL SECURITY;
-- ============================================================================
