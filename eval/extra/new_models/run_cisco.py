"""Cisco pii-scanner (cisco-ai/pii-scanner, 141M) on arc-tagger-test-v1 Nemotron-PII (typed + speech-style), and on
ordinary-chat subsets for over-masking. Same 150-word windows / edge trimming / output format as run_baselines.py.
Thresholds: 0.5 global and token for every category (the model card's placeholder; no tuning on test data).
usage: run_cisco.py SUBSET OUT_DIR"""
import json, os, re, sys, time
os.environ["OMP_NUM_THREADS"] = "4"
import torch; torch.set_num_threads(4)
from transformers import AutoModel
S, OUT = sys.argv[1:3]; D = os.path.expanduser("~/workspace/arc_eval/testset/data")
m = AutoModel.from_pretrained(os.path.expanduser("~/workspace/arc_eval/newmodels/cisco_pii"), trust_remote_code=True).eval()
MAP = {"EMAIL_ADDRESS": "email", "PHONE_NUMBER": "phone_number", "CREDIT_CARD_NUMBER": "card_account_number", "BANK_ACCOUNT_NUMBER": "card_account_number",
       "BANK_ROUTING_CODE": "card_account_number", "SOCIAL_SECURITY_NUMBER": "gov_id", "PASSPORT_NUMBER": "gov_id", "DRIVER_LICENSE_NUMBER": "gov_id",
       "TAX_IDENTIFICATION_NUMBER": "gov_id", "PATIENT_ID_NUMBER": "gov_id", "MEDICAL_LICENSE_NUMBER": "gov_id", "IP_ADDRESS": "url_handle"}
P = "safety.pii."; TRIM = re.compile(r"^(?:[^\w]+|'s|'S|n't|')$")
def fn(t):
    with torch.inference_mode(): r = m.predict(t, global_threshold=0.5, token_threshold=0.5)
    return [(s["start"], s["end"], s["label"], float(s["score"])) for s in r["spans"]]
t0 = time.time()
with open(f"{OUT}/cisco_pii__{S}.jsonl", "w") as f:
    for n, r in enumerate(map(json.loads, open(f"{D}/{S}.jsonl"))):
        rec = {"id": r["id"]}
        for c, W in (("text", r["words"]), ("asr_style", r["asr_style"]["words"])):
            sp = []
            for w0 in range(0, len(W), 150):
                ch = W[w0:w0 + 150]; off, k = [], 0
                for w in ch: off.append((k, k + len(w))); k += len(w) + 1
                for a, b, lab, sc in fn(" ".join(ch)):
                    ix = [i for i, (x, y) in enumerate(off) if x < b and y > a]
                    if lab not in MAP or not ix: continue
                    i, j = ix[0], ix[-1] + 1
                    while i < j and TRIM.match(ch[i]): i += 1
                    while j > i and TRIM.match(ch[j - 1]): j -= 1
                    if j > i: sp.append([P + MAP[lab], w0 + i, w0 + j, round(sc, 6)])
            rec[c] = {"spans": sp}
        f.write(json.dumps(rec) + "\n")
        if n % 300 == 0: print(S, n, f"{time.time()-t0:.0f}s", flush=True)
print(S, "done", f"{time.time()-t0:.0f}s", flush=True)
