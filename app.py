import os, json, re
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Any, Dict
from groq import Groq

client = Groq(api_key=os.environ["GROQ_API_KEY"])

app = FastAPI()
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

class Req(BaseModel):
    document_id: str
    text: str
    schema: Dict[str, Any]

SYSTEM_PROMPT = """You are a precise invoice data extraction engine. Read the invoice text and extract exactly this JSON structure:

{
  "vendor": string (the biller's proper name, exactly as written in the text),
  "currency": string (ISO 4217 3-letter code, e.g. USD, EUR, GBP, INR, JPY — convert words/symbols like "euros", "pounds sterling", "₹" to the correct code),
  "total_amount": integer (the total in the main unit, no separators/symbols/decimals — convert spelled-out numbers like "twelve thousand four hundred eighty" to 12480, convert Indian-style grouping like "1,24,800" to 124800, convert suffixes like "12K" to 12000),
  "invoice_date": string in ISO format YYYY-MM-DD,
  "due_in_days": integer (e.g. "Net 30" -> 30, "payable within 45 days" -> 45, "due in two weeks" -> 14),
  "is_paid": boolean (true if the text indicates paid/settled/paid in full, false if awaiting/pending/unpaid/due),
  "priority": one of "low", "normal", "high", "urgent". Only use "low", "high", or "urgent" if the text EXPLICITLY states or clearly labels the priority/urgency level (e.g. contains the word "urgent", "high priority", "low priority", "ASAP", "ignore", "not urgent", "whenever", etc.). If the text does not explicitly indicate any priority/urgency level, you MUST return "normal". Do NOT infer priority from generic invoice tone, amount size, or wording that isn't clearly about urgency,
  "contact_email": string, all lowercase,
  "line_items": array of objects, each with exactly {"sku": string, "quantity": integer, "unit_price": integer}, in the same order they appear in the text,
  "item_count": integer (the number of line items)
}

Rules:
- Return ONLY this JSON object with these exact keys — no extras, no missing keys, no markdown, no explanation.
- All numeric fields must be JSON numbers, not strings.
- vendor must be copied exactly as written in the text (verbatim).
- currency must always be a valid 3-letter ISO 4217 code, uppercase.
- contact_email must be lowercase.
- line_items must preserve the original order of appearance in the text.
- item_count must equal the length of line_items.
"""

def normalize(data: dict) -> dict:
    out = dict(data)

    # currency: force uppercase 3-letter
    if isinstance(out.get("currency"), str):
        out["currency"] = out["currency"].strip().upper()[:3]

    # contact_email: force lowercase
    if isinstance(out.get("contact_email"), str):
        out["contact_email"] = out["contact_email"].strip().lower()

    # priority: force lowercase, fallback normal
    if isinstance(out.get("priority"), str):
        p = out["priority"].strip().lower()
        out["priority"] = p if p in ("low", "normal", "high", "urgent") else "normal"
    else:
        out["priority"] = "normal"

    # total_amount, due_in_days -> int
    for key in ("total_amount", "due_in_days"):
        try:
            out[key] = int(round(float(out.get(key))))
        except Exception:
            out[key] = out.get(key)

    # is_paid -> bool
    val = out.get("is_paid")
    if not isinstance(val, bool):
        out["is_paid"] = str(val).strip().lower() in ("true", "yes", "paid")

    # invoice_date -> keep string
    if out.get("invoice_date") is not None:
        out["invoice_date"] = str(out["invoice_date"]).strip()

    # vendor -> keep string
    if out.get("vendor") is not None:
        out["vendor"] = str(out["vendor"]).strip()

    # line_items -> coerce quantity/unit_price to int
    items = out.get("line_items")
    if isinstance(items, list):
        cleaned = []
        for it in items:
            if not isinstance(it, dict):
                continue
            sku = str(it.get("sku", "")).strip()
            try:
                qty = int(round(float(it.get("quantity"))))
            except Exception:
                qty = it.get("quantity")
            try:
                price = int(round(float(it.get("unit_price"))))
            except Exception:
                price = it.get("unit_price")
            cleaned.append({"sku": sku, "quantity": qty, "unit_price": price})
        out["line_items"] = cleaned
        out["item_count"] = len(cleaned)
    else:
        out["line_items"] = []
        out["item_count"] = 0

    return out

@app.post("/extract")
def extract(req: Req):
    completion = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": req.text}
        ],
        temperature=0,
        response_format={"type": "json_object"}
    )

    raw = completion.choices[0].message.content.strip()
    try:
        data = json.loads(raw)
    except Exception:
        data = {}

    result = normalize(data)

    # Ensure all required keys exist even if extraction failed
    defaults = {
        "vendor": None, "currency": None, "total_amount": None,
        "invoice_date": None, "due_in_days": None, "is_paid": False,
        "priority": "normal", "contact_email": None,
        "line_items": [], "item_count": 0
    }
    for k, v in defaults.items():
        result.setdefault(k, v)

    return result

@app.get("/")
def root():
    return {"status": "ok"}
