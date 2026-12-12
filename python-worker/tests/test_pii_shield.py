"""Tests for PII Shield: geometry preservation, masking rules, hold handling, NER layer.

Run from the repo root:  python -m pytest squad2_pii/tests -q
"""
import copy
import json
import os
import tempfile
import unittest

from PIL import Image

from squad2_pii import ner_layer, pii_shield

W, H = 1000, 1400
NER_OK = ner_layer.status()["available"]


def _block(bid, text, y, *, doc="DOC-101", page=1, blocked=False, conf=0.97):
    px = [[100, y], [800, y], [800, y + 40], [100, y + 40]]
    poly = [[round(a / W, 6), round(b / H, 6)] for a, b in px]
    return {"block_id": bid, "evidence_id": f"{doc}:p{page}:b{bid}", "raw_text": text,
            "downstream_value": None if blocked else text, "blocked_downstream": blocked,
            "calibrated_confidence": conf, "bounding_box": px,
            "x": poly[0][0], "y": poly[0][1], "width": round(700 / W, 6), "height": round(40 / H, 6),
            "polygon": poly}


def _doc(lines, *, status="AUTO_COMPLETE", page_action="PARTIAL_OR_FULL_EXTRACTION", blocked=(), doc="DOC-101"):
    blocks = [_block(i + 1, t, 60 + i * 60, doc=doc, blocked=(i + 1) in blocked) for i, t in enumerate(lines)]
    return {"schema_version": "1.0",
            "coordinate_system": {"type": "normalized", "origin": "top_left", "units": "ratio_0_to_1",
                                  "reference_image": "preprocessed_page_image",
                                  "geometry": "bounding_box_and_polygon"},
            "claim_document_id": doc, "document_id": doc, "document_status": status,
            "pages": [{"page_number": 1, "image_width_px": W, "image_height_px": H,
                       "page_action": page_action, "rfi_reasons": [], "text_blocks": blocks}]}


LINES = ["ASG EYE HOSPITALS",                              # 1 letterhead
         "Patient: Sunita Sharma  Age/Sex: 62/Female",    # 2 label name
         "MRN: 458921",                                    # 3
         "Diagnosis: Mature Cataract",                     # 4 kept
         "Mobile: 9876543210",                             # 5
         "Admission Date: 08/12/2026"]                     # 6 kept


class GeometryPreserved(unittest.TestCase):
    def setUp(self):
        self.out = pii_shield.shield_document(_doc(LINES))
        self.page = self.out["pages"][0]

    def test_contract_header(self):
        self.assertEqual(self.out["schema_version"], "1.0")
        self.assertEqual(self.out["coordinate_system"]["reference_image"], "masked_page_image")
        self.assertEqual(self.out["coordinate_system"]["origin"], "top_left")

    def test_every_block_keeps_exact_reader_coordinates(self):
        src = _doc(LINES)["pages"][0]["text_blocks"]
        self.assertEqual(len(self.page["text_blocks"]), len(src))
        for got, want in zip(self.page["text_blocks"], src):
            self.assertEqual(got["evidence_id"], want["evidence_id"])
            for f in pii_shield.GEOMETRY_FIELDS:
                self.assertEqual(got[f], want[f], f)

    def test_page_size_preserved(self):
        self.assertEqual((self.page["image_width_px"], self.page["image_height_px"]), (W, H))

    def test_redacted_flags_follow_masking(self):
        flags = {b["block_id"]: b["redacted"] for b in self.page["text_blocks"]}
        self.assertEqual(flags, {1: False, 2: True, 3: True, 4: False, 5: True, 6: False})

    def test_block_text_never_contains_pii(self):
        joined = " ".join(b["text"] for b in self.page["text_blocks"])
        for secret in ("Sunita", "Sharma", "458921", "9876543210"):
            self.assertNotIn(secret, joined)
        self.assertIn("Mature Cataract", joined)

    def test_masked_text_span_offsets_are_exact(self):
        for b in self.page["text_blocks"]:
            s, e = b["masked_text_span"]
            self.assertEqual(self.page["masked_text"][s:e], b["text"])

    def test_log_links_back_to_evidence_ids(self):
        ids = {i for e in self.page["redaction_log"] for i in e["evidence_ids"]}
        self.assertEqual(ids, {"DOC-101:p1:b2", "DOC-101:p1:b3", "DOC-101:p1:b5"})

    def test_input_not_mutated_and_log_has_no_values(self):
        doc = _doc(LINES)
        before = copy.deepcopy(doc)
        out = pii_shield.shield_document(doc)
        self.assertEqual(doc, before)
        self.assertNotIn("Sunita", json.dumps(out["pages"][0]["redaction_log"]))


class HeldAndBlocked(unittest.TestCase):
    def test_partial_rescan_does_not_hold_good_pages(self):
        """Regression: document_status PARTIAL_RFI_RESCAN used to hold every page."""
        out = pii_shield.shield_document(_doc(LINES, status="PARTIAL_RFI_RESCAN"))
        self.assertEqual(out["pages"][0]["status"], "OK")
        self.assertTrue(out["ready_for_extraction"])

    def test_page_level_hold_withholds_everything(self):
        out = pii_shield.shield_document(_doc(LINES, page_action="TRIGGER_PAGE_RFI_RESCAN"))
        p = out["pages"][0]
        self.assertEqual((p["status"], p["masked_text"], p["text_blocks"]), ("HELD_BY_READER", "", []))
        self.assertFalse(out["ready_for_extraction"])

    def test_reader_blocked_block_has_geometry_but_no_text(self):
        out = pii_shield.shield_document(_doc(LINES, blocked={2}))
        b = out["pages"][0]["text_blocks"][1]
        self.assertFalse(b["released"])
        self.assertIsNone(b["text"])
        self.assertTrue(b["redacted"])
        self.assertTrue(b["bounding_box"])


class ImageMasking(unittest.TestCase):
    def _run(self, doc, image_size=(W, H)):
        tmp = tempfile.mkdtemp()
        src = os.path.join(tmp, "DOC-101_p1_clean.png")
        Image.new("RGB", image_size, (255, 255, 255)).save(src)
        doc["pages"][0]["preprocessed_image_path"] = src
        out_dir = os.path.join(tmp, "masked")
        os.makedirs(out_dir)
        out = pii_shield.shield_document(doc, image_out_dir=out_dir)
        return out["pages"][0], out_dir

    def test_masked_image_same_size_and_painted(self):
        page, out_dir = self._run(_doc(LINES))
        self.assertEqual(page["image_status"], "MASKED")
        img = Image.open(os.path.join(out_dir, page["masked_image_path"]))
        self.assertEqual(img.size, (W, H))
        self.assertEqual(img.getpixel((400, 60 + 60 + 20)), (0, 0, 0))     # block 2 painted
        self.assertEqual(img.getpixel((400, 60 + 3 * 60 + 20)), (255, 255, 255))  # block 4 untouched

    def test_blocked_block_is_painted_too(self):
        """Regression: Reader-blocked blocks were visible in the masked image."""
        page, out_dir = self._run(_doc(LINES, blocked={4}))
        img = Image.open(os.path.join(out_dir, page["masked_image_path"]))
        self.assertEqual(img.getpixel((400, 60 + 3 * 60 + 20)), (0, 0, 0))

    def test_size_mismatch_is_not_released(self):
        page, out_dir = self._run(_doc(LINES), image_size=(W // 2, H // 2))
        self.assertEqual(page["image_status"], "NOT_RELEASED_SIZE_MISMATCH")
        self.assertIsNone(page["masked_image_path"])
        self.assertEqual(os.listdir(out_dir), [])

    def test_missing_geometry_on_pii_block_is_not_released(self):
        doc = _doc(LINES)
        doc["pages"][0]["text_blocks"][1]["bounding_box"] = None
        page, out_dir = self._run(doc)
        self.assertEqual(page["image_status"], "NOT_RELEASED_MISSING_GEOMETRY")
        self.assertEqual(os.listdir(out_dir), [])


class ResidualVerification(unittest.TestCase):
    def _run(self, ocr_text):
        tmp = tempfile.mkdtemp()
        src = os.path.join(tmp, "DOC-101_p1_clean.png")
        Image.new("RGB", (W, H), (255, 255, 255)).save(src)
        doc = _doc(LINES)
        doc["pages"][0]["preprocessed_image_path"] = src
        out_dir = os.path.join(tmp, "masked")
        os.makedirs(out_dir)
        out = pii_shield.shield_document(doc, image_out_dir=out_dir, verify_ocr=lambda _p: ocr_text)
        return out["pages"][0], out_dir

    def test_clean_reread_releases_image(self):
        page, out_dir = self._run("ASG EYE HOSPITALS\nDiagnosis: Mature Cataract\nAdmission Date: 08/12/2026")
        self.assertEqual(page["image_status"], "MASKED")
        self.assertEqual(len(os.listdir(out_dir)), 1)

    def test_visible_pii_in_reread_withholds_and_deletes_image(self):
        page, out_dir = self._run("Diagnosis: Mature Cataract\nAadhaar 2345 6789 0123\nMobile 9123456780")
        self.assertEqual(page["image_status"], "NOT_RELEASED_RESIDUAL_PII")
        self.assertIsNone(page["masked_image_path"])
        self.assertTrue(page["needs_human_review"])
        self.assertEqual(os.listdir(out_dir), [])

    def test_visible_patient_name_in_reread_withholds_image(self):
        page, _ = self._run("Sunita Sharma follow up")
        self.assertEqual(page["image_status"], "NOT_RELEASED_RESIDUAL_PII")

    def test_verifier_crash_never_releases(self):
        tmp = tempfile.mkdtemp()
        src = os.path.join(tmp, "DOC-101_p1_clean.png")
        Image.new("RGB", (W, H), (255, 255, 255)).save(src)
        doc = _doc(LINES)
        doc["pages"][0]["preprocessed_image_path"] = src
        out_dir = os.path.join(tmp, "masked")
        os.makedirs(out_dir)

        def boom(_p):
            raise RuntimeError("ocr down")
        page = pii_shield.shield_document(doc, image_out_dir=out_dir, verify_ocr=boom)["pages"][0]
        self.assertEqual(page["image_status"], "NOT_RELEASED_VERIFY_ERROR")
        self.assertEqual(os.listdir(out_dir), [])


class Rules(unittest.TestCase):
    def test_aadhaar_phone_email_pan_abha(self):
        t = "Aadhaar 2345 6789 0123\nPh 9876543210\nmail a.b@x.com\nPAN ABCDE1234F\nABHA 12-3456-7890-1234"
        m, _ = pii_shield.mask_text(t)
        for s in ("2345", "9876543210", "a.b@x.com", "ABCDE1234F", "12-3456"):
            self.assertNotIn(s, m)

    def test_clinical_content_kept(self):
        t = "Diagnosis: Disc herniation at L4-L5\nCT value 120 mg/dL\nICD M51.2\nDate: 08/12/2026"
        self.assertEqual(pii_shield.mask_text(t)[0], t)

    def test_name_propagation_masks_later_mentions(self):
        m, _ = pii_shield.mask_text("Patient: Sunita Sharma\nMrs. Sharma was advised rest.\nSunita is stable.")
        self.assertNotIn("Sharma", m)
        self.assertNotIn("Sunita", m)

    def test_propagation_spans_blocks_of_a_document(self):
        doc = _doc(["Patient: Sunita Sharma", "Follow up with Sunita in 2 weeks"])
        out = pii_shield.shield_document(doc)
        self.assertNotIn("Sunita", out["masked_text"])

    def test_doctor_name_kept(self):
        m, _ = pii_shield.mask_text("Patient: Ravi Kumar\nReferred by: Dr. Mehta")
        self.assertIn("Dr. Mehta", m)

    def test_age_and_gender_are_never_masked(self):
        cases = {
            "Age / Sex 62 / Female": "Age / Sex 62 / Female",
            "Age: 48  Sex: Male": "Age: 48  Sex: Male",
            "Gender: Female": "Gender: Female",
            "62 year old female with cataract": "62 year old female with cataract",
            "Patient: Ravi Kumar  Age/Sex: 48/M": "Patient: [NAME]  Age/Sex: 48/M",
            "Name: Ravi Kumar, 48 yrs, Male": "Name: [NAME], 48 yrs, Male",
            "Patient's Name Mrs. Sunita Sharma Age / Sex 62 / Female": "Patient's Name [NAME] Age / Sex 62 / Female",
        }
        for src, want in cases.items():
            self.assertEqual(pii_shield.mask_text(src)[0], want, src)

    def test_age_sex_cell_after_name_label_is_not_taken_as_the_name(self):
        t = "Patient's Name\n62 Years / Female\nMrs. Sunita Sharma"
        m, _ = pii_shield.mask_text(t)
        self.assertIn("62 Years / Female", m)
        self.assertNotIn("Sunita", m)
        for v in ("Female", "34/F", "48 yrs", "Male"):
            self.assertEqual(pii_shield.mask_text(f"Patient's Name\n{v}")[0], f"Patient's Name\n{v}")

    def test_table_style_fields_without_colon(self):
        m, _ = pii_shield.mask_text("Patient's Name Mrs. Sunita Sharma Age / Sex 62 / Female\n"
                                    "Permanent Address 12, Civil Lines, Near Collectorate, Indore - 452001")
        self.assertNotIn("Sunita", m)
        self.assertNotIn("Civil", m)
        self.assertIn("Age / Sex 62 / Female", m)

    def test_label_less_street_address_line(self):
        m, _ = pii_shield.mask_text("ASG HOSPITAL\nPatient: Ravi Kumar\nB-12, Model Town, Station Road, Gwalior - 474001")
        self.assertNotIn("Station Road", m)
        self.assertNotIn("B-12", m)

    def test_clinical_lines_survive_ocr_noise(self):
        t = "PROCEDURE: RIGHT EYE Phacoemulsification with Foldable Hydrophobic Acrylic IOL (SEO20A)"
        self.assertEqual(pii_shield.mask_text(t)[0], t)

    def test_letterhead_phone_kept_patient_phone_masked(self):
        m, _ = pii_shield.mask_text("CITY CARE HOSPITAL Ph 0731-2523456\nPatient: Ravi Kumar\nMobile: 9876543210")
        self.assertIn("0731-2523456", m)
        self.assertNotIn("9876543210", m)


@unittest.skipUnless(NER_OK, "spaCy model not installed")
class NER(unittest.TestCase):
    def test_unlabelled_person_and_place_in_running_text(self):
        t = "The attendant, Meenakshi Iyer, brought him from Ujjain after the fall."
        m, log = pii_shield.mask_text(t)
        self.assertNotIn("Meenakshi", m)
        self.assertNotIn("Iyer", m)
        self.assertNotIn("Ujjain", m)
        self.assertTrue(any(e["rule"].startswith("ner_") for e in log))

    def test_all_caps_line(self):
        m, _ = pii_shield.mask_text("PATIENT RAMESH VERMA ADMITTED FOR CATARACT SURGERY")
        self.assertNotIn("RAMESH", m)

    def test_eponymous_disease_and_drug_not_masked(self):
        t = "History of Parkinson disease. Tab. Omega-3 daily."
        self.assertEqual(pii_shield.mask_text(t)[0], t)

    def test_ner_can_be_disabled(self):
        os.environ["PII_NER_DISABLE"] = "1"
        try:
            self.assertIn("Meenakshi", pii_shield.mask_text("Seen with Meenakshi Iyer today.")[0])
        finally:
            del os.environ["PII_NER_DISABLE"]


if __name__ == "__main__":
    unittest.main()
