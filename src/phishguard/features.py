# URL normalization and domain/homograph features shared by the training script, the app and the Kaggle notebook.

import math
import random
import re
import unicodedata
from collections import Counter

import numpy as np
import tldextract
from rapidfuzz.distance import Levenshtein
from rapidfuzz import process

# Offline public suffix list snapshot, so extraction never hits the network.
_EXTRACT = tldextract.TLDExtract(suffix_list_urls=())

BRANDS = [
    # Global brands that phishing kits copy most often.
    "paypal", "google", "gmail", "youtube", "apple", "icloud", "microsoft", "outlook", "office",
    "live", "hotmail", "facebook", "instagram", "whatsapp", "messenger", "twitter", "linkedin",
    "netflix", "amazon", "ebay", "spotify", "dropbox", "adobe", "docusign", "binance", "coinbase",
    "metamask", "blockchain", "kraken", "steam", "steamcommunity", "roblox", "discord", "telegram",
    "tiktok", "yahoo", "aol", "dhl", "fedex", "ups", "usps", "wellsfargo", "chase", "bankofamerica",
    "citibank", "hsbc", "americanexpress", "visa", "mastercard", "booking", "airbnb", "alibaba",
    "aliexpress", "uniswap", "opensea", "github", "vinted", "zoom", "wetransfer", "irs",
    # Indonesian banks, wallets and marketplaces.
    "bca", "klikbca", "bri", "mandiri", "bankmandiri", "livinbymandiri", "bni", "btn", "cimbniaga",
    "danamon", "permatabank", "bsi", "jenius", "jago", "seabank", "dana", "ovo", "gopay", "gojek",
    "grab", "shopee", "shopeepay", "tokopedia", "bukalapak", "lazada", "blibli", "traveloka",
    "tiket", "pegadaian", "bpjs", "djp", "pajak", "kemenkeu", "telkomsel", "indihome", "pln",
]

FREE_HOSTING = {
    "web.app", "firebaseapp.com", "github.io", "000webhostapp.com", "weebly.com", "wixsite.com",
    "blogspot.com", "netlify.app", "vercel.app", "pages.dev", "workers.dev", "herokuapp.com",
    "glitch.me", "repl.co", "ngrok.io", "ngrok-free.app", "duckdns.org", "azurewebsites.net",
    "appspot.com", "webflow.io", "square.site", "godaddysites.com", "myqcloud.com", "r2.dev",
    "ipfs.io", "dweb.link", "framer.app", "gitbook.io", "sharepoint.com", "translate.goog",
}

SUSPICIOUS_WORDS = [
    "login", "logon", "signin", "verify", "verification", "secure", "security", "account",
    "update", "confirm", "wallet", "support", "unlock", "recovery", "auth", "billing",
    "bonus", "claim", "reward", "airdrop", "gift", "free", "promo",
]

# Subset of Unicode TR39 confusables: Latin letter -> visually identical letters from other scripts.
CONFUSABLES = {
    "a": ["а", "ɑ", "α"],
    "c": ["с", "ϲ"],
    "d": ["ԁ"],
    "e": ["е", "ҽ"],
    "h": ["һ"],
    "i": ["і", "ı", "ι"],
    "j": ["ј"],
    "k": ["κ"],
    "l": ["ӏ", "Ι"],
    "n": ["ո"],
    "o": ["о", "ο", "օ"],
    "p": ["р", "ρ"],
    "q": ["ԛ"],
    "s": ["ѕ"],
    "u": ["ս"],
    "v": ["ν"],
    "w": ["ԝ"],
    "x": ["х", "χ"],
    "y": ["у", "γ"],
}
SKELETON = {glyph: latin for latin, glyphs in CONFUSABLES.items() for glyph in glyphs}
SKELETON.update({"0": "o", "1": "l", "3": "e", "5": "s", "à": "a", "á": "a", "é": "e"})

B_FEATURES = [
    "host_len", "n_labels", "n_subdomains", "n_hyphens", "n_digits", "digit_ratio",
    "letter_ratio", "entropy", "is_ip", "tld_len", "longest_label", "suspicious_words",
    "free_hosting", "brand_in_subdomain",
]
HOMOGRAPH_FEATURES = [
    "is_punycode", "n_non_ascii", "mixed_script", "skeleton_brand_match", "brand_edit_distance",
]
C_FEATURES = B_FEATURES + HOMOGRAPH_FEATURES

_IP_RE = re.compile(r"^\d{1,3}(\.\d{1,3}){3}$")


def normalize_url(url: str) -> str:
    # Reduce a URL to its lowercase host: no scheme, userinfo, port, path, query or leading www.
    s = str(url).strip()
    s = re.sub(r"^[a-zA-Z][a-zA-Z0-9+.-]*://", "", s)
    s = re.split(r"[/?#\\]", s, maxsplit=1)[0]
    s = s.rsplit("@", 1)[-1]
    s = s.split(":", 1)[0] if s.count(":") == 1 else s
    s = s.strip(".").lower()
    if s.startswith("www."):
        s = s[4:]
    return s


def _to_unicode(host: str) -> str:
    labels = []
    for label in host.split("."):
        if label.startswith("xn--"):
            try:
                label = label.encode("ascii").decode("idna")
            except (UnicodeError, ValueError):
                pass
        labels.append(label)
    return ".".join(labels)


def _to_ascii(host: str) -> str:
    try:
        return host.encode("idna").decode("ascii")
    except (UnicodeError, ValueError):
        return host


def _script(ch: str) -> str:
    try:
        return unicodedata.name(ch).split()[0]
    except ValueError:
        return "UNKNOWN"


def skeleton(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    return "".join(SKELETON.get(ch, ch) for ch in text)


def _entropy(s: str) -> float:
    if not s:
        return 0.0
    counts = Counter(s)
    return -sum(c / len(s) * math.log2(c / len(s)) for c in counts.values())


def extract_features(url_or_host: str) -> dict:
    # Return domain features (scenario B) plus homograph features (scenario C) for one URL.
    host = normalize_url(url_or_host)
    uni = _to_unicode(host)
    asc = _to_ascii(uni)
    parts = _EXTRACT(uni)
    suffix = parts.suffix
    domain_label = parts.domain or uni.split(".")[0]
    registered = f"{parts.domain}.{suffix}" if suffix else uni
    labels = [label for label in uni.split(".") if label]
    letters = sum(ch.isalpha() for ch in uni)
    digits = sum(ch.isdigit() for ch in uni)
    n = max(len(uni), 1)

    skel = skeleton(domain_label)
    # A genuine brand label (google, tokopedia) is measured against the other brands, not against itself.
    candidates = [b for b in BRANDS if b != domain_label]
    match = process.extractOne(skel, candidates, scorer=Levenshtein.distance)
    distance = int(match[1]) if match else 99
    sub_tokens = set(re.split(r"[.\-_]", skeleton(parts.subdomain))) - {""}

    mixed = 0
    for label in labels:
        scripts = {_script(ch) for ch in label if ch.isalpha()}
        if len(scripts) > 1:
            mixed = 1
            break

    return {
        "host": host,
        "registered_domain": registered,
        "tld": suffix.split(".")[-1] if suffix else "",
        "host_len": len(asc),
        "n_labels": len(labels),
        "n_subdomains": len([s for s in parts.subdomain.split(".") if s]),
        "n_hyphens": uni.count("-"),
        "n_digits": digits,
        "digit_ratio": digits / n,
        "letter_ratio": letters / n,
        "entropy": _entropy(domain_label),
        "is_ip": int(bool(_IP_RE.match(host))),
        "tld_len": len(suffix),
        "longest_label": max((len(label) for label in labels), default=0),
        "suspicious_words": sum(word in asc for word in SUSPICIOUS_WORDS),
        "free_hosting": int(registered in FREE_HOSTING or any(asc.endswith("." + f) for f in FREE_HOSTING)),
        # A brand name in the subdomain while the registered domain is someone else's.
        "brand_in_subdomain": int(bool(sub_tokens & set(BRANDS)) and skel not in BRANDS),
        "is_punycode": int("xn--" in asc),
        "n_non_ascii": sum(ord(ch) > 127 for ch in uni),
        "mixed_script": mixed,
        # Looks exactly like a brand once confusables are folded, but is not that brand.
        "skeleton_brand_match": int(skel in BRANDS and domain_label != skel),
        "brand_edit_distance": min(distance, 10),
    }


def to_matrix(rows: list[dict], feature_names: list[str], tld_vocab: list[str]) -> np.ndarray:
    # Numeric matrix: the listed features followed by one-hot TLD columns (unknown TLDs go to 'other').
    tld_index = {t: i for i, t in enumerate(tld_vocab)}
    out = np.zeros((len(rows), len(feature_names) + len(tld_vocab) + 1), dtype=np.float32)
    for r, row in enumerate(rows):
        for c, name in enumerate(feature_names):
            out[r, c] = row[name]
        out[r, len(feature_names) + tld_index.get(row["tld"], len(tld_vocab))] = 1.0
    return out


def matrix_columns(feature_names: list[str], tld_vocab: list[str]) -> list[str]:
    return list(feature_names) + [f"tld_{t}" for t in tld_vocab] + ["tld_other"]


def make_homograph(host: str, rng: random.Random, max_swaps: int = 2) -> str | None:
    # Swap 1-2 Latin letters in the second-level label for look-alike letters; None if nothing can be swapped.
    parts = _EXTRACT(host)
    label = parts.domain
    spots = [i for i, ch in enumerate(label) if ch in CONFUSABLES]
    if not spots:
        return None
    chars = list(label)
    for i in rng.sample(spots, k=min(len(spots), rng.randint(1, max_swaps))):
        chars[i] = rng.choice(CONFUSABLES[chars[i]])
    fake = "".join(chars)
    prefix = f"{parts.subdomain}." if parts.subdomain else ""
    return f"{prefix}{fake}.{parts.suffix}" if parts.suffix else fake
