import io
import os
import json
import pandas as pd
from pydantic import BaseModel
import streamlit as st
from google import genai
from google.genai import types


class StreetMapping(BaseModel):
    raw_street: str
    standardized_street: str
    confidence: str  # "high", "medium", or "low"
    notes: str


class StreetBatchResult(BaseModel):
    mappings: list[StreetMapping]


def get_gemini_client() -> genai.Client:
    api_key = os.getenv("GEMINI_API_KEY") or st.secrets.get("GEMINI_API_KEY", "")
    if not api_key:
        st.error("Missing GEMINI_API_KEY. Set it as an environment variable or in .streamlit/secrets.toml.")
        st.stop()
    return genai.Client(api_key=api_key)


def load_uploaded_file(uploaded_file) -> pd.DataFrame:
    name = uploaded_file.name.lower()
    if name.endswith(".csv"):
        return pd.read_csv(uploaded_file)
    if name.endswith((".xlsx", ".xls")):
        return pd.read_excel(uploaded_file)
    raise ValueError("Unsupported file type. Upload a .csv, .xlsx, or .xls file.")


def quick_pandas_cleanup(series: pd.Series) -> list[str]:
    cleaned = (
        series.fillna("")
        .astype(str)
        .str.strip()
        .str.replace(r"\s+", " ", regex=True)
    )
    return sorted([val for val in cleaned.unique() if val])


def standardize_unique_streets(
    client: genai.Client,
    unique_streets: list[str],
    standard_format: str,
    model_name: str = "gemini-2.5-flash",
) -> dict[str, StreetMapping]:
    if not unique_streets:
        return {}

    prompt = f"""
You are a municipal data-cleaning assistant for the City of Norman, Oklahoma.
Standardize each raw street name below to follow this target format:
{standard_format}

Rules:
- Group variants like "lindsey", "Lindsey St", "LINDSEY ST." into one consistent canonical street name.
- Preserve directional prefixes or suffixes (N, S, E, W, NW, NE, SW, SE) only when appropriate for the target format.
- Do not invent new streets or guess when a value is blank, a non-street note, or ambiguous—mark confidence as "low" and explain in notes.
- Return one StreetMapping item for every input string in the list.

Raw streets:
{json.dumps(unique_streets)}
"""

    response = client.models.generate_content(
        model=model_name,
        contents=prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=StreetBatchResult,
            temperature=0.1,
        ),
    )

    parsed = StreetBatchResult.model_validate_json(response.text)
    return {item.raw_street: item for item in parsed.mappings}


def to_excel_bytes(df: pd.DataFrame) -> bytes:
    buffer = io.BytesIO()
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        df.to_excel(writer, index=False, sheet_name="Cleaned_Data")
    buffer.seek(0)
    return buffer.getvalue()


def main():
    st.set_page_config(page_title="Norman Street Name Cleaner", layout="wide")
    st.title("Street Name Standardizer (Pandas + Gemini)")
    st.caption("Upload a CSV or Excel file to standardize street names and export a clean file.")

    standard_format = st.sidebar.text_input(
        "Target Street Format",
        value="Title Case with standard USPS/municipal suffix (e.g., 'Lindsey St', 'W Robinson St', '36th Ave NW')",
    )
    model_name = st.sidebar.selectbox(
        "Gemini Model",
        options=["gemini-2.5-flash", "gemini-2.5-pro"],
        index=0,
    )

    uploaded_file = st.file_uploader("Upload CSV or Excel file", type=["csv", "xlsx", "xls"])
    if uploaded_file is None:
        st.info("Upload a `.csv`, `.xlsx`, or `.xls` file to get started.")
        return

    try:
        df = load_uploaded_file(uploaded_file)
    except Exception as exc:
        st.error(f"Could not read file: {exc}")
        return

    if df.empty:
        st.warning("The uploaded file has no rows.")
        return

    st.subheader("1. Select the Street Column")
    street_col = st.selectbox("Column containing street names", options=df.columns.tolist())

    if st.button("Standardize Street Names", type="primary"):
        client = get_gemini_client()
        unique_streets = quick_pandas_cleanup(df[street_col])

        with st.spinner(f"Standardizing {len(unique_streets)} unique street values with Gemini..."):
            mapping_dict = standardize_unique_streets(
                client=client,
                unique_streets=unique_streets,
                standard_format=standard_format,
                model_name=model_name,
            )

        cleaned_df = df.copy()
        trimmed_col = (
            cleaned_df[street_col]
            .fillna("")
            .astype(str)
            .str.strip()
            .str.replace(r"\s+", " ", regex=True)
        )

        cleaned_df["standardized_street"] = trimmed_col.map(
            lambda x: mapping_dict[x].standardized_street if x in mapping_dict else x
        )
        cleaned_df["street_match_confidence"] = trimmed_col.map(
            lambda x: mapping_dict[x].confidence if x in mapping_dict else "low"
        )
        cleaned_df["street_clean_notes"] = trimmed_col.map(
            lambda x: mapping_dict[x].notes if x in mapping_dict else ""
        )

        st.session_state["cleaned_df"] = cleaned_df

    if "cleaned_df" in st.session_state:
        cleaned_df = st.session_state["cleaned_df"]

        st.subheader("2. Review Cleaned Data")
        low_conf = cleaned_df[cleaned_df["street_match_confidence"] != "high"]
        if not low_conf.empty:
            st.warning(f"{len(low_conf)} row(s) have medium or low confidence—check `street_clean_notes` before using downstream.")

        st.dataframe(cleaned_df.head(50), use_container_width=True)

        st.subheader("3. Download Cleaned File")
        col1, col2 = st.columns(2)
        with col1:
            csv_bytes = cleaned_df.to_csv(index=False).encode("utf-8")
            st.download_button(
                label="Download Cleaned CSV",
                data=csv_bytes,
                file_name="standardized_streets.csv",
                mime="text/csv",
            )
        with col2:
            excel_bytes = to_excel_bytes(cleaned_df)
            st.download_button(
                label="Download Cleaned Excel (.xlsx)",
                data=excel_bytes,
                file_name="standardized_streets.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            )


if __name__ == "__main__":
    main()
