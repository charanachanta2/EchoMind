#!/usr/bin/env python3
"""Make Twilio ring YOUR phone and start the Voice Companion call:   python scripts/call_me.py +91XXXXXXXXXX
Needs in .env: TWILIO_ACCOUNT_SID, TWILIO_AUTH_TOKEN, TWILIO_PHONE_NUMBER (your Twilio number), PUBLIC_BASE_URL (tunnel URL).
On a trial account the number you call must be verified in the Twilio console. The app (python app.py) and tunnel must be running."""
import base64, os, sys, urllib.parse, urllib.request, urllib.error
from pathlib import Path
for raw in (Path(__file__).resolve().parents[1] / ".env").read_text(encoding="utf-8").splitlines() if (Path(__file__).resolve().parents[1] / ".env").exists() else []:
    if "=" in raw and not raw.strip().startswith("#"):
        k, v = raw.split("=", 1); os.environ.setdefault(k.strip(), v.strip().strip("\"'"))
need = ["TWILIO_ACCOUNT_SID", "TWILIO_AUTH_TOKEN", "TWILIO_PHONE_NUMBER", "PUBLIC_BASE_URL"]
missing = [k for k in need if not os.environ.get(k, "").strip()]
if len(sys.argv) != 2 or missing: sys.exit("Usage: python scripts/call_me.py +91XXXXXXXXXX\nMissing in .env: " + ", ".join(missing or ["(none)"]))
sid, tok = os.environ["TWILIO_ACCOUNT_SID"].strip(), os.environ["TWILIO_AUTH_TOKEN"].strip()
data = urllib.parse.urlencode({"To": sys.argv[1], "From": os.environ["TWILIO_PHONE_NUMBER"].strip(), "Url": os.environ["PUBLIC_BASE_URL"].strip().rstrip("/") + "/voice/incoming"}).encode()
req = urllib.request.Request("https://api.twilio.com/2010-04-01/Accounts/%s/Calls.json" % sid, data=data, method="POST",
                             headers={"Authorization": "Basic " + base64.b64encode(("%s:%s" % (sid, tok)).encode()).decode()})
try: print("Calling... status:", urllib.request.urlopen(req, timeout=20).status)
except urllib.error.HTTPError as e: sys.exit("Twilio error %s: %s" % (e.code, e.read().decode()[:300]))
