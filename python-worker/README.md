# PII Shield (Sprint 1, Team 2) — text + image masking, coordinates preserved

Takes Team 1's Reader OCR JSON, masks personal data in **text and images**, and hands clean text (plus redacted page images) to the Extractor (Team 3).

## Run

```bash
# Text-only (same as before)
python pii_shield.py <folder or file> [<more folders>...] masked_output.json

# Text + masked images  (images written next to the JSON by default)
python pii_shield.py <folder> ... masked_output.json --images

# Text + masked images into a chosen directory
python pii_shield.py <folder> ... masked_output.json --images ./masked_images

# Testing only: also emit text for pages the Reader held
python pii_shield.py <folder> masked_testing.json --include-held --images

# Independent leak checks
python tools/verify_masking.py <TD folder> masked_output.json
python tools/verify_patients.py <Patient_xx root> masked_output.json
```

Image masking uses Pillow, which is installed by the parent `Sprint-2_Team-3/requirements.txt`. Install dependencies once from the parent folder; do not install a separate module-specific requirements file. The Supabase runner loads the single `.env` file from the parent folder.

## Input

Reader JSON as delivered by Team 1 (`*_ocr.json`). Images are auto-discovered from:

- `pages[].preprocessed_image_path` (if the path exists on disk)
- sibling `preprocessed/` folder next to `docs/` (e.g. `Patient_01_.../preprocessed/P01_Lab_Report_p1_clean.png`)

Never used or copied: `full_raw_audit_text` (contains unmasked PII).

## Output

**JSON** (for Team 3):

```json
{
  "pii_shield_version": "1.2",
  "masked_images_dir": "/abs/path/to/masked_images",
  "documents": [{
    "doc_id": "P01_Discharge_Summary",
    "case_id": "Patient_01",
    "ready_for_extraction": true,
    "masked_text": "...Patient's Name\n[NAME]\n...",
    "total_redactions": 6,
    "pages": [{
      "page": 1,
      "status": "OK",
      "masked_text": "...",
      "masked_image_path": "P01_Discharge_Summary_p1_masked.png",
      "masked_image_dir": "/abs/path/to/masked_images",
      "redaction_log": [{"type": "NAME", "rule": "label_name_nextline", "block_ids": [6], ...}]
    }]
  }]
}
```

**Images**: one PNG per page with PII regions blacked out using the OCR block bounding boxes. File names are `{doc_id}_p{N}_masked.png`. Only the basename is stored in the JSON so patient-name folders never leak.

Team 3 should only process documents with `ready_for_extraction: true` and read `masked_text` (and optionally the masked images).

Placeholders: `[NAME] [ADDRESS] [PIN] [PHONE] [AADHAAR] [MRN] [DOB] [EMAIL] [ABHA_ID] [PAN] [NUMERIC_ID]`.

## Masked vs kept

- **Masked**: patient/relative name, patient address and PIN, patient mobile/phone, Aadhaar, ABHA, MRN/UHID, DOB, email, PAN.
- **Kept**: diagnosis, procedure, dates, lab values and ranges, ICD/package codes, age/sex, referring doctor name and registration numbers. Hospital/lab letterhead contacts (first lines above the first patient identifier) stay visible on both text and image.

## Safety behaviour

- Reader holds are respected. Held pages emit **no text** and (unless `--include-held`) no image.
- Blocks the Reader blocked (`blocked_downstream: true`) are skipped.
- The redaction log never holds the original value.
- Calibrated OCR confidence < 0.60 → strict mode + `needs_human_review`.

## Results on the supplied dataset (Patient_01–05, 20 documents)

- 20 documents released by the Reader, all masked: **60 redactions, 0 leaks**, clinical facts preserved.
- **20 masked images** produced under `masked_images/`.
- `case_id` is `Patient_01` etc.; folder names containing patient names are never copied into the JSON.

## Known limits

- Unlabelled names/places rely on the NER model; `en_core_web_sm` is the minimum, use `en_core_web_trf` in production.
- Image redaction depends on OCR bounding boxes; if a block has no `bounding_box`, that span is only masked in text.
- Handwritten or very noisy scans need re-testing. Add Presidio/NER if real documents show misses.


## v2.0 changes

**Geometry Contract 1.0 preserved.** Every page now carries `text_blocks[]` with the Reader's `block_id`,
`evidence_id`, `x`, `y`, `width`, `height`, `polygon` and `bounding_box` copied unchanged, plus
`text` (masked), `redacted`, `redaction_types` and `masked_text_span` (exact offsets into the page's
`masked_text`). `coordinate_system.reference_image` is set to `masked_page_image`; page pixel size
(`image_width_px` x `image_height_px`) is preserved and the masked PNG is verified to have the same size.
The Extractor cites `evidence_id`s; coordinates are copied from these blocks, never produced by the LLM.

**Detection layers.** structured IDs (Aadhaar+Verhoeff, ABHA, PAN, phone, e-mail, MRN, PIN) -> label rules
-> NER (`ner_layer.py`, spaCy) for names/places in running text -> place gazetteer -> name propagation
(a name found anywhere in a document is masked everywhere in it). Doctor names stay visible.
NER is optional: if the model is missing the shield warns and falls back to rules (`ner.available` in the output).

**Bug fixes.**
- `PARTIAL_RFI_RESCAN` on the document used to hold *every* page; now only `page_action` decides per page.
- Blocks the Reader blocked (`blocked_downstream`) were left visible in the masked image; they are now painted.
- An image whose size differs from the Reader's reported size, or a PII block with no bounding box, is no
  longer released (`image_status` explains why) instead of being silently mis-masked.
- `db_runner` queried the case list twice.

**Config.** `PII_NER_MODEL`, `PII_NER_ALLOWLIST`, `PII_GAZETTEER_EXTRA`, `PII_NER_DISABLE=1`.

**Image safety net (`--verify-images` / `PII_VERIFY_IMAGES=1`).** The shield can only paint text the OCR
detected. After painting, the page image is OCR'd again; if sensitive text is still legible the image is
deleted, `image_status` = `NOT_RELEASED_RESIDUAL_PII` and the page is flagged `needs_human_review`. A crashing
verifier never releases an image. The CLI uses Tesseract for the re-read; `db_runner` uses the Reader's
PaddleOCR engine. Image statuses: `MASKED`, `NOT_RELEASED_*` (`RESIDUAL_PII`, `SIZE_MISMATCH`,
`MISSING_GEOMETRY`, `VERIFY_ERROR`, `NO_PILLOW`, `ERROR`), `NO_IMAGE`, `HELD`, `NOT_REQUESTED`.

**Table-style forms.** `Patient's Name   Mrs. X` and `Permanent Address   12, ...` (no colon) are masked, and a
label-less street-address line (several commas plus road/nagar/colony...) is masked as an address.
Hospital letterhead addresses and phone numbers above the first patient identifier stay visible.

## Accuracy

No detector can guarantee 100%. Measure it: `python -m squad2_pii.eval.recall_eval your_cases.json`
(labelled real, de-identified OCR text). Target >= 99.5% recall per identifier type, tune for recall over
precision, and send `needs_human_review` pages to a person. The built-in cases are a smoke test only.
