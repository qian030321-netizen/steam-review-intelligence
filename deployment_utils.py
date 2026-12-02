from __future__ import annotations

import html
import re
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import shap
from scipy import sparse
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

ROOT = Path(__file__).resolve().parent
OUTPUT_DIR = ROOT / "outputs"
DELIVERY_DIR = OUTPUT_DIR / "final_delivery"
BUNDLE_PATH = DELIVERY_DIR / "deployment_bundle.joblib"

_SENTIMENT = SentimentIntensityAnalyzer()
URL_RE = re.compile(r"(?:https?://|www\.)\S+", flags=re.IGNORECASE)
STEAM_IMAGE_RE = re.compile(r"\{STEAM_CLAN_IMAGE\}/[^\s]+", flags=re.IGNORECASE)
HTML_TAG_RE = re.compile(r"<[^>]+>")
SPACE_RE = re.compile(r"\s+")
WORD_RE = re.compile(r"\b[\w']+\b", flags=re.UNICODE)
SENTENCE_RE = re.compile(r"[.!?]+")

TEXT_NUMERIC_FEATURES = [
    "review_char_len",
    "review_word_count",
    "review_unique_word_ratio",
    "review_sentence_count",
    "review_exclamation_count",
    "review_question_count",
    "review_uppercase_ratio",
    "review_digit_ratio",
    "sentiment_compound",
    "sentiment_positive",
    "sentiment_negative",
    "sentiment_neutral",
]

STRUCTURED_NUMERIC_FEATURES = [
    "playtime_hours",
    "log1p_playtime",
    "has_text",
    "steam_purchase",
    "received_for_free",
    "game_is_free",
    "review_month",
    "review_year",
    "month_index",
    "game_age_days",
    "game_age_years",
    "has_hardware",
    "system_ram_mb",
    "vram_mb",
    "prior_positive_share",
    "prior_positive_share_3m",
    "prior_3m_total_reviews",
    "prior_month_announcement_count",
    "prior_3m_announcement_count",
    "prior_month_patchnote_count",
]

STRUCTURED_CATEGORICAL_FEATURES = [
    "genre_group",
    "os_family",
    "release_stage",
    "cpu_vendor",
    "gpu_vendor",
]


def clean_text(value: object) -> str:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return ""
    text = html.unescape(str(value))
    text = STEAM_IMAGE_RE.sub(" ", text)
    text = URL_RE.sub(" ", text)
    text = HTML_TAG_RE.sub(" ", text)
    text = text.replace("\x00", " ").replace("\r", " ").replace("\n", " ")
    return SPACE_RE.sub(" ", text).strip()


def release_stage(days: float) -> str:
    if pd.isna(days):
        return "unknown"
    if days < 365:
        return "under_1_year"
    if days < 365 * 3:
        return "1_to_3_years"
    if days < 365 * 5:
        return "3_to_5_years"
    return "over_5_years"


def load_bundle(path: Path | str = BUNDLE_PATH) -> dict[str, Any]:
    return joblib.load(Path(path))


def compute_text_statistics(text: str) -> pd.DataFrame:
    cleaned = clean_text(text)
    words = WORD_RE.findall(cleaned)
    word_count = len(words)
    unique_count = len({word.lower() for word in words})
    sentence_count = max(1, len(SENTENCE_RE.findall(cleaned))) if cleaned else 0
    letters = len(re.findall(r"[A-Za-z]", cleaned))
    uppercase = len(re.findall(r"[A-Z]", cleaned))
    sentiment = _SENTIMENT.polarity_scores(cleaned)
    record = {
        "review_char_len": len(cleaned),
        "review_word_count": word_count,
        "review_unique_word_ratio": (
            unique_count / word_count if word_count else np.nan
        ),
        "review_sentence_count": sentence_count,
        "review_exclamation_count": cleaned.count("!"),
        "review_question_count": cleaned.count("?"),
        "review_uppercase_ratio": uppercase / letters if letters else 0.0,
        "review_digit_ratio": (
            sum(character.isdigit() for character in cleaned) / len(cleaned)
            if cleaned
            else 0.0
        ),
        "sentiment_compound": sentiment["compound"],
        "sentiment_positive": sentiment["pos"],
        "sentiment_negative": sentiment["neg"],
        "sentiment_neutral": sentiment["neu"],
    }
    return pd.DataFrame([record], columns=TEXT_NUMERIC_FEATURES)


def build_structured_record(
    bundle: dict[str, Any],
    *,
    game: str,
    month_utc: str,
    review_date: str | pd.Timestamp | None,
    review_text: str,
    playtime_hours: float,
    steam_purchase: bool,
    received_for_free: bool,
    written_during_early_access: bool,
    os_family: str,
    cpu_vendor: str,
    gpu_vendor: str,
    system_ram_mb: float | None,
    vram_mb: float | None,
) -> pd.DataFrame:
    games = bundle["games"].set_index("game")
    if game not in games.index:
        raise ValueError(f"Unknown game: {game}")
    metadata = games.loc[game]
    monthly = bundle["monthly"]
    history = monthly.loc[
        monthly["game"].eq(game) & monthly["month_utc"].eq(month_utc)
    ]
    if history.empty:
        raise ValueError(f"No monthly context exists for {game} in {month_utc}")
    history = history.iloc[0]
    month_start = pd.Timestamp(f"{month_utc}-01")
    exact_review_date = (
        month_start.normalize()
        if review_date is None
        else pd.Timestamp(review_date).tz_localize(None).normalize()
    )
    if exact_review_date.strftime("%Y-%m") != month_utc:
        raise ValueError("review_date and month_utc must refer to the same month")
    release_date = pd.Timestamp(metadata["steam_release_date"])
    game_age_days = float((exact_review_date - release_date).days)
    has_hardware = int(
        os_family != "missing"
        or cpu_vendor != "missing"
        or gpu_vendor != "missing"
        or pd.notna(system_ram_mb)
        or pd.notna(vram_mb)
    )
    record = {
        "playtime_hours": float(playtime_hours),
        "log1p_playtime": float(np.log1p(max(playtime_hours, 0.0) * 60.0)),
        "has_text": int(bool(clean_text(review_text))),
        "steam_purchase": int(bool(steam_purchase)),
        "received_for_free": int(bool(received_for_free)),
        "game_is_free": int(bool(metadata["is_free"])),
        "review_month": month_start.month,
        "review_year": month_start.year,
        "month_index": int(history["month_index"]),
        "game_age_days": game_age_days,
        "game_age_years": game_age_days / 365.25,
        "has_hardware": has_hardware,
        "system_ram_mb": np.nan if system_ram_mb is None else float(system_ram_mb),
        "vram_mb": np.nan if vram_mb is None else float(vram_mb),
        "prior_positive_share": history.get("prior_positive_share", np.nan),
        "prior_positive_share_3m": history.get(
            "prior_positive_share_3m", np.nan
        ),
        "prior_3m_total_reviews": history.get("prior_3m_total_reviews", np.nan),
        "prior_month_announcement_count": history.get(
            "prior_month_announcement_count", np.nan
        ),
        "prior_3m_announcement_count": history.get(
            "prior_3m_announcement_count", np.nan
        ),
        "prior_month_patchnote_count": history.get(
            "prior_month_patchnote_count", np.nan
        ),
        "genre_group": metadata["genre_group"],
        "os_family": os_family,
        "release_stage": release_stage(game_age_days),
        "cpu_vendor": cpu_vendor,
        "gpu_vendor": gpu_vendor,
    }
    return pd.DataFrame([record])[
        STRUCTURED_NUMERIC_FEATURES + STRUCTURED_CATEGORICAL_FEATURES
    ]


def transform_review(
    bundle: dict[str, Any],
    structured: pd.DataFrame,
    review_text: str,
) -> sparse.csr_matrix:
    text_stats = compute_text_statistics(review_text)
    text_stat_matrix = bundle["text_statistics_preprocessor"].transform(text_stats)
    model_text = clean_text(review_text).lower()
    tfidf = bundle["tfidf_vectorizer"].transform([model_text])
    text_svd = bundle["tfidf_svd"].transform(tfidf)
    structured_matrix = bundle["structured_preprocessor"].transform(structured)
    matrix = sparse.hstack(
        [
            sparse.csr_matrix(text_stat_matrix),
            sparse.csr_matrix(text_svd),
            sparse.csr_matrix(structured_matrix),
        ],
        format="csr",
    )
    expected = bundle["feature_count"]
    if matrix.shape[1] != expected:
        raise ValueError(
            f"Reconstructed feature count {matrix.shape[1]} != {expected}"
        )
    return matrix


def top_shap_contributions(
    bundle: dict[str, Any],
    matrix: sparse.csr_matrix,
    top_n: int = 10,
) -> pd.DataFrame:
    explainer = shap.TreeExplainer(bundle["model"])
    values = explainer.shap_values(matrix)
    if isinstance(values, list):
        values = values[-1]
    values = np.asarray(values).reshape(-1)
    names = bundle["shap_names"].copy()
    names["shap_value"] = values[: len(names)]
    result = names.loc[
        names["shap_value"].ne(0),
        ["display_name", "feature_block", "shap_value"],
    ].copy()
    result["direction"] = np.where(
        result["shap_value"] >= 0, "推向推荐", "推向不推荐"
    )
    return result.reindex(
        result["shap_value"].abs().sort_values(ascending=False).index
    ).head(top_n)


def topic_keyword_matches(
    bundle: dict[str, Any],
    text: str,
    top_n: int = 3,
) -> pd.DataFrame:
    cleaned = clean_text(text).lower()
    tokens = set(re.findall(r"[a-z][a-z0-9']*", cleaned))
    rows = []
    for topic_id, group in bundle["topic_terms"].groupby("topic_id"):
        score = 0.0
        matched_terms = []
        for row in group.itertuples():
            term = str(row.term).lower()
            if (" " in term and term in cleaned) or (term in tokens):
                score += float(row.topic_word_probability)
                matched_terms.append(term)
        label = group["topic_label"].iloc[0]
        rows.append(
            {
                "topic_id": int(topic_id),
                "topic_label": label,
                "keyword_overlap_score": score,
                "matched_terms": ", ".join(matched_terms),
            }
        )
    result = pd.DataFrame(rows)
    total = result["keyword_overlap_score"].sum()
    result["normalized_keyword_overlap"] = (
        result["keyword_overlap_score"] / total if total > 0 else 0.0
    )
    return result.sort_values(
        ["keyword_overlap_score", "topic_id"], ascending=[False, True]
    ).head(top_n)


def predict_review(
    bundle: dict[str, Any],
    *,
    review_text: str,
    game: str,
    month_utc: str,
    review_date: str | pd.Timestamp | None = None,
    playtime_hours: float,
    steam_purchase: bool,
    received_for_free: bool,
    written_during_early_access: bool,
    os_family: str,
    cpu_vendor: str,
    gpu_vendor: str,
    system_ram_mb: float | None = None,
    vram_mb: float | None = None,
    include_shap: bool = True,
) -> dict[str, Any]:
    structured = build_structured_record(
        bundle,
        game=game,
        month_utc=month_utc,
        review_date=review_date,
        review_text=review_text,
        playtime_hours=playtime_hours,
        steam_purchase=steam_purchase,
        received_for_free=received_for_free,
        written_during_early_access=written_during_early_access,
        os_family=os_family,
        cpu_vendor=cpu_vendor,
        gpu_vendor=gpu_vendor,
        system_ram_mb=system_ram_mb,
        vram_mb=vram_mb,
    )
    matrix = transform_review(bundle, structured, review_text)
    probability = float(bundle["model"].predict_proba(matrix)[0, 1])
    threshold = float(bundle["threshold"])
    return {
        "probability_recommend": probability,
        "threshold": threshold,
        "prediction": int(probability >= threshold),
        "text_statistics": compute_text_statistics(review_text).iloc[0].to_dict(),
        "structured_features": structured.iloc[0].to_dict(),
        "shap_contributions": (
            top_shap_contributions(bundle, matrix)
            if include_shap
            else pd.DataFrame()
        ),
        "topic_matches": topic_keyword_matches(bundle, review_text),
    }


def sample_test_rows(
    bundle: dict[str, Any],
    sample_size: int = 50,
    seed: int = 20261202,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    test = pd.read_parquet(ROOT / "outputs" / "processed" / "splits" / "test.parquet")
    predictions = pd.read_csv(
        ROOT
        / "outputs"
        / "phase3_modeling"
        / "tables"
        / "test_predictions.csv"
    )
    predictions = predictions.loc[
        predictions["candidate_id"].eq("fused__xgboost"),
        ["recommendationid", "probability_positive", "prediction"],
    ]
    sample = test.sample(
        n=min(sample_size, len(test)), random_state=seed
    ).reset_index(drop=True)
    sample["recommendationid"] = sample["recommendationid"].astype(str)
    predictions["recommendationid"] = predictions["recommendationid"].astype(str)
    sample = sample.merge(
        predictions, on="recommendationid", how="left", validate="one_to_one"
    )
    return sample, predictions
