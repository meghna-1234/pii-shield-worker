
import json
import sys
from collections import defaultdict

from squad2_pii import ner_layer, pii_shield

BUILTIN = [
    # unlabelled names / places in running text
    {"kind": "NAME", "text": "He was brought to casualty by his brother Vikram Singh Rathore at 3 am.",
     "secrets": ["Vikram", "Rathore"], "keep": ["casualty"]},
    {"kind": "NAME", "text": "Ms. Anjali Deshmukh complained of lower back pain for 2 weeks.",
     "secrets": ["Anjali", "Deshmukh"], "keep": ["lower back pain"]},
    {"kind": "NAME", "text": "Discharge advice explained to patient and his wife Kavita.",
     "secrets": ["Kavita"], "keep": ["Discharge advice"]},
    {"kind": "NAME", "text": "PATIENT RAMESH VERMA ADMITTED FOR CATARACT SURGERY",
     "secrets": ["RAMESH", "VERMA"], "keep": ["CATARACT SURGERY"]},
    {"kind": "NAME", "text": "Name: Mohd. Irfan Ansari\nAge/Sex: 45/M\nDiagnosis: Disc herniation L4-L5",
     "secrets": ["Irfan", "Ansari"], "keep": ["Disc herniation L4-L5"]},
    {"kind": "ADDRESS", "text": "Patient resides in Ujjain and travelled to Indore for the MRI.",
     "secrets": ["Ujjain", "Indore"], "keep": ["MRI"]},
    {"kind": "ADDRESS", "text": "Address: H-12, Shyam Nagar, Near Gandhi Chowk\nBhopal 462001\nDiagnosis: Fracture shaft femur",
     "secrets": ["Shyam Nagar", "Gandhi", "462001"], "keep": ["Fracture shaft femur"]},
    # structured identifiers, with OCR damage
    {"kind": "AADHAAR", "text": "Aadhaar No: 2345 6789 0123", "secrets": ["2345 6789 0123"], "keep": []},
    {"kind": "AADHAAR", "text": "UID 2345-6789-0123 verified", "secrets": ["2345-6789-0123"], "keep": ["verified"]},
    {"kind": "PHONE", "text": "Contact: +91 98765 43210", "secrets": ["98765 43210"], "keep": []},
    {"kind": "PHONE", "text": "Mob 98765-43210 (attendant)", "secrets": ["98765-43210"], "keep": ["attendant"]},
    {"kind": "PHONE", "text": "Ph: 9B76543210", "secrets": ["9B76543210"], "keep": []},   # OCR B for 8
    {"kind": "EMAIL", "text": "email: sunita.sharma92@gmail.com", "secrets": ["sunita.sharma92@gmail.com"], "keep": []},
    {"kind": "MRN", "text": "UHID 00458921 / MRN: 458921", "secrets": ["00458921", "458921"], "keep": []},
    {"kind": "DOB", "text": "DOB: 14/03/1962", "secrets": ["14/03/1962"], "keep": []},
    {"kind": "PAN", "text": "PAN ABCDE1234F", "secrets": ["ABCDE1234F"], "keep": []},
    {"kind": "ABHA", "text": "ABHA 12-3456-7890-1234", "secrets": ["12-3456-7890-1234"], "keep": []},
    # must NOT be masked
    {"kind": "KEEP", "text": "Admission Date: 08/12/2026\nDischarge Date: 10/12/2026\nHb 11.2 g/dL Platelets 250000",
     "secrets": [], "keep": ["08/12/2026", "10/12/2026", "11.2 g/dL", "250000"]},
    {"kind": "KEEP", "text": "Procedure: Phacoemulsification with Foldable IOL\nTab. Ciprofloxacin 500 mg BD x 5 days",
     "secrets": [], "keep": ["Phacoemulsification", "Ciprofloxacin 500 mg BD"]},
    {"kind": "KEEP", "text": "Referred by Dr. Anil Mehta. History of Parkinson disease.",
     "secrets": [], "keep": ["Dr. Anil Mehta", "Parkinson disease"]},
    {"kind": "KEEP", "text": "MRI: Nerve root impingement on the left at L4-L5.",
     "secrets": [], "keep": ["Nerve root impingement"]},
]


def evaluate(cases):
    leaked, over = [], []
    by_kind = defaultdict(lambda: [0, 0])          # kind -> [secrets total, secrets leaked]
    keep_total = keep_lost = 0
    for c in cases:
        masked, _ = pii_shield.mask_text(c["text"])
        for s in c["secrets"]:
            by_kind[c["kind"]][0] += 1
            if s in masked:
                by_kind[c["kind"]][1] += 1
                leaked.append((c["kind"], s, masked))
        for k in c["keep"]:
            keep_total += 1
            if k not in masked:
                keep_lost += 1
                over.append((k, masked))
    return by_kind, keep_total, keep_lost, leaked, over


def main(argv):
    cases = json.load(open(argv[0], encoding="utf-8")) if argv else BUILTIN
    by_kind, keep_total, keep_lost, leaked, over = evaluate(cases)
    print(f"NER: {ner_layer.status()}")
    print(f"{'kind':10} {'secrets':>8} {'leaked':>7} {'recall':>8}")
    tot = lk = 0
    for kind, (n, l) in sorted(by_kind.items()):
        if kind == "KEEP":
            continue
        tot, lk = tot + n, lk + l
        print(f"{kind:10} {n:8d} {l:7d} {100 * (n - l) / n:7.1f}%")
    if tot:
        print(f"{'ALL':10} {tot:8d} {lk:7d} {100 * (tot - lk) / tot:7.1f}%")
    print(f"clinical text preserved: {keep_total - keep_lost}/{keep_total}")
    for kind, s, m in leaked:
        print(f"  LEAK [{kind}] {s!r} in {m!r}")
    for k, m in over:
        print(f"  OVER-MASKED {k!r} in {m!r}")
    return 1 if leaked else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
