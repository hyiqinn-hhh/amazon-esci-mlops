"""Apply Person 1's text preparation to raw API inputs."""

import html
import re

import pandas as pd

PRODUCT_FIELDS = (
    "product_title", "product_description", "product_bullet_point", "product_brand", "product_color",
)
MODEL_COLUMNS = (
    "query_text", "product_text", "product_title_clean", "product_brand_clean", "product_color_clean",
    "query_length", *(f"{name}_clean_length" for name in PRODUCT_FIELDS), "product_text_length",
    "query_missing", *(f"{name}_clean_missing" for name in PRODUCT_FIELDS),
)
SPACE = re.compile(r"\s+")
SCRIPT_OR_STYLE = re.compile(r"<(script|style)\b[^>]*>.*?</\1\s*>", re.I | re.S)
HTML_TAG = re.compile(
    r"</?(?:a|abbr|b|blockquote|body|br|caption|center|code|dd|div|dl|dt|em|font|h[1-6]|head|hr|html|i|img|li|ol|p|pre|s|small|span|strong|sub|sup|table|tbody|td|th|thead|tr|u|ul)\b[^>]*>",
    re.I,
)


def clean_product_text(value):
    if pd.isna(value):
        return ""
    text = SCRIPT_OR_STYLE.sub(" ", html.unescape(value))
    return SPACE.sub(" ", HTML_TAG.sub(" ", text)).strip()


def build_product_text(title, description, bullets, brand, color):
    parts = []
    seen = set()
    for label, value in (("Title", title), ("Details", description or bullets), ("Brand", brand), ("Color", color)):
        if value and value.casefold() not in seen:
            parts.append(f"{label}: {value}")
            seen.add(value.casefold())
    return "\n".join(parts)


def prepare_candidates(raw: pd.DataFrame) -> pd.DataFrame:
    """Return model inputs plus cleaned product fields useful for monitoring."""
    result = pd.DataFrame(index=raw.index)
    result["query_text"] = raw["query"].fillna("").str.replace(SPACE, " ", regex=True).str.strip()
    result["query_length"] = result["query_text"].str.len()
    result["query_missing"] = result["query_text"].eq("")
    clean_columns = []
    for name in PRODUCT_FIELDS:
        column = f"{name}_clean"
        clean_columns.append(column)
        result[column] = raw[name].map(clean_product_text)
        result[f"{column}_length"] = result[column].str.len()
        result[f"{column}_missing"] = result[column].eq("")
    result["product_text"] = [
        build_product_text(*values) for values in result[clean_columns].itertuples(index=False, name=None)
    ]
    result["product_text_length"] = result["product_text"].str.len()
    return result
