-- Adds single-use, 5-minute-expiring SHA-256 dispatch tokens for pg_net ->
-- Edge Function authentication so triggers do not depend on manual secret sync.

ALTER TABLE pii_shield_internal.dispatch_logs
  ADD COLUMN IF NOT EXISTS token_hash text,
  ADD COLUMN IF NOT EXISTS expires_at timestamptz,
  ADD COLUMN IF NOT EXISTS consumed_at timestamptz;

-- Replace any placeholder value in Vault with a strong random hex secret.
DO $$
DECLARE
  v_id uuid;
  v_cur text;
BEGIN
  SELECT id, decrypted_secret INTO v_id, v_cur
  FROM vault.decrypted_secrets
  WHERE name = 'pii_shield_dispatch_secret'
  LIMIT 1;

  IF v_id IS NOT NULL AND (v_cur IS NULL OR v_cur LIKE '<%>') THEN
    PERFORM vault.update_secret(
      v_id,
      pg_catalog.encode(pg_catalog.sha256(pg_catalog.convert_to(pg_catalog.gen_random_uuid()::text, 'UTF8')), 'hex')
    );
  END IF;
END $$;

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
  v_dispatch_id uuid;
  v_token text;
  v_token_hash text;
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

  -- Duplicate prevention: avoid firing multiple pg_net calls for the same case
  -- within the same transaction or within a 3-second doc-burst window.
  IF EXISTS (
    SELECT 1
      FROM pii_shield_internal.dispatch_logs dl
     WHERE dl.case_id = v_case_id
       AND dl.dispatch_status IN ('QUEUED', 'DISPATCHED')
       AND (
         dl.pg_txid = pg_catalog.txid_current()
         OR (TG_TABLE_NAME = 'claim_documents' AND dl.created_at > pg_catalog.now() - interval '3 seconds')
       )
  ) THEN
    INSERT INTO pii_shield_internal.dispatch_logs (
      case_id, case_number, doc_id, trigger_source, dispatch_status
    ) VALUES (
      v_case_id, v_case_number, v_doc_id, TG_TABLE_NAME || ':' || TG_OP, 'COALESCED_DUPLICATE'
    );
    RETURN NEW;
  END IF;

  IF v_base_url IS NULL OR v_base_url = '' THEN
    INSERT INTO pii_shield_internal.dispatch_logs (
      case_id, case_number, doc_id, trigger_source, dispatch_status
    ) VALUES (
      v_case_id, v_case_number, v_doc_id, TG_TABLE_NAME || ':' || TG_OP, 'SKIPPED_MISSING_PROJECT_URL'
    );
    RETURN NEW;
  END IF;

  v_dispatch_id := pg_catalog.gen_random_uuid();
  v_token := pg_catalog.replace(pg_catalog.gen_random_uuid()::text, '-', '')
          || pg_catalog.replace(pg_catalog.gen_random_uuid()::text, '-', '');
  v_token_hash := pg_catalog.encode(pg_catalog.sha256(pg_catalog.convert_to(v_token, 'UTF8')), 'hex');

  INSERT INTO pii_shield_internal.dispatch_logs (
    dispatch_id, case_id, case_number, doc_id, trigger_source, dispatch_status, token_hash, expires_at
  ) VALUES (
    v_dispatch_id, v_case_id, v_case_number, v_doc_id, TG_TABLE_NAME || ':' || TG_OP, 'QUEUED',
    v_token_hash, pg_catalog.now() + interval '5 minutes'
  );

  SELECT net.http_post(
    url := v_base_url || '/functions/v1/pii-shield-dispatch',
    body := jsonb_build_object(
      'dispatch_id', v_dispatch_id,
      'case_id', v_case_id,
      'case_number', v_case_number,
      'doc_id', v_doc_id,
      'trigger_source', TG_TABLE_NAME || ':' || TG_OP
    ),
    params := '{}'::jsonb,
    headers := jsonb_build_object(
      'Content-Type', 'application/json',
      'x-dispatch-id', v_dispatch_id::text,
      'x-dispatch-token', v_token
    ),
    timeout_milliseconds := 5000
  ) INTO v_req_id;

  UPDATE pii_shield_internal.dispatch_logs
     SET pg_net_request_id = v_req_id
   WHERE dispatch_id = v_dispatch_id;

  RETURN NEW;
END;
$$;

REVOKE ALL ON FUNCTION pii_shield_internal.dispatch_pii_shield() FROM PUBLIC;
