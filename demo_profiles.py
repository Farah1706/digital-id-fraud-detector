"""Private demo presets shared by the app and the reproducible walkthrough.

The public selector uses scenario purpose labels. The profile names and fixture
mappings below stay internal so a jury sees the evidence on the document itself
rather than a test-harness identity label.
"""
from datetime import date


PROFILES = {
    "Gorjana Filovski": {
        "user_id": "DEMO-GORJANA", "username": "gorjana_demo", "phone": "PHONE-GORJANA",
        "device_id": "DEVICE-GORJANA", "dob": "1991-09-04",
        "issue_date": "2017-12-11", "expiry_date": "2027-12-11",
        "document": "06_clean_legitimate_document.jpg", "selfie": "07_clean_legitimate_selfie.jpg",
        "date_note": "The document visibly labels date of birth, date of issue and date of expiry.",
    },
    "Arbër Buzoku": {
        "user_id": "DEMO-ARBER", "username": "arber_demo", "phone": "PHONE-ARBER",
        "device_id": "DEVICE-ARBER", "dob": "1970-02-28",
        "issue_date": "2018-06-12", "expiry_date": "2028-06-12",
        "document": "04_forged_document.jpg", "selfie": "05_forged_document_selfie.jpg",
        "date_note": "The document visibly labels date of birth, date of issue and date of expiry.",
    },
    "Katja Podiznik": {
        "user_id": "DEMO-KATJA", "username": "katja_demo", "phone": "PHONE-KATJA",
        "device_id": "DEVICE-KATJA", "dob": "1988-12-09",
        "issue_date": "2015-05-15", "expiry_date": "2025-05-15",
        "document": "01_expired_document.jpg", "selfie": "02_expired_selfie.jpg",
        "date_note": "The document visibly labels date of birth, date of issue and date of expiry; the expiry is before the attempt date.",
    },
}
DEFAULT_PROFILE = "Gorjana Filovski"
FORGED_PROFILE = "Arbër Buzoku"
EXPIRED_PROFILE = "Katja Podiznik"
WRONG_FACE_SELFIE = "03_wrong_face_selfie.jpg"

# These labels are the only scenario identities shown in Verification.
DEMO_SCENARIOS = {
    "Clean legitimate user": {"profile": DEFAULT_PROFILE},
    "Forged document": {"profile": FORGED_PROFILE},
    "Expired document": {"profile": EXPIRED_PROFILE},
    "Wrong face": {"profile": DEFAULT_PROFILE, "wrong_selfie": True},
    "Missing selfie": {"profile": DEFAULT_PROFILE, "missing_selfie": True},
    "Age / DOB contradiction": {"profile": DEFAULT_PROFILE, "age_delta": 6},
    "Impossible document dates": {"profile": DEFAULT_PROFILE, "issue_date": "2029-01-05",
                                   "expiry_date": "2030-01-05"},
    "Exact document reuse": {"profile": DEFAULT_PROFILE, "sequence": "exact_reuse"},
    "Credential stuffing": {
        "profile": DEFAULT_PROFILE, "sequence": "credential_stuffing",
        "overrides": {"user_id": "DEMO-STUFF", "username": "acct_01", "phone": "PHONE-STUFF",
                      "device_id": "DEVICE-STUFF", "ip_address": "203.0.113.7",
                      "login_success": False},
    },
}
DEMO_SCENARIO_LABELS = tuple(DEMO_SCENARIOS)


def form_values(profile=DEFAULT_PROFILE, *, today=None):
    today = today or date.today()
    values = {k: v for k, v in PROFILES[profile].items()
              if k in {"user_id", "username", "phone", "device_id", "dob", "issue_date", "expiry_date"}}
    dob = date.fromisoformat(values["dob"])
    values.update(declared_age=today.year - dob.year - ((today.month, today.day) < (dob.month, dob.day)),
                  ip_address="192.0.2.10", login_success=True)
    return values
