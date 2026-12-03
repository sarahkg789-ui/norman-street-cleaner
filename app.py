import io
import os
import re
import json
import time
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
        st.error("Missing GEMINI_API_KEY. Set it in Streamlit Secrets or as an environment variable.")
        st.stop()
    return genai.Client(api_key=api_key)


def get_sheet_names(uploaded_file) -> list[str]:
    name = uploaded_file.name.lower()
    if name.endswith(".csv"):
        return ["CSV"]
    if name.endswith((".xlsx", ".xls")):
        uploaded_file.seek(0)
        excel_file = pd.ExcelFile(uploaded_file)
        return excel_file.sheet_names
    raise ValueError(f"Unsupported file type: {uploaded_file.name}")


def load_file_sheet(uploaded_file, sheet_name: str) -> pd.DataFrame:
    name = uploaded_file.name.lower()
    uploaded_file.seek(0)
    if name.endswith(".csv"):
        return pd.read_csv(uploaded_file)
    if name.endswith((".xlsx", ".xls")):
        return pd.read_excel(uploaded_file, sheet_name=sheet_name)
    raise ValueError(f"Unsupported file type: {uploaded_file.name}")


def clean_series_strings(series: pd.Series) -> pd.Series:
    return (
        series.fillna("")
        .astype(str)
        .str.strip()
        .str.replace(r"\s+", " ", regex=True)
    )


def extract_vpd_pair(val) -> tuple[int | None, int | None]:
    """
    Extract up to two pure integer VPD numbers from strings like:
    - 'NB 665vpd - 68mph / SB 683vpd - 65mph (10/16/20)' -> (665, 683)
    - '12450vpd' or '12,450' -> (12450, None)
    """
    if pd.isna(val):
        return None, None
    text = str(val).strip()
    if not text:
        return None, None

    # 1. Look for numbers followed by 'vpd' (case-insensitive, allowing commas)
    matches = re.findall(r"(\d[\d,]*)\s*vpd\b", text, flags=re.IGNORECASE)

    # 2. Fallback: remove date parentheticals like (10/16/20) and mph values, then extract remaining numbers
    if not matches:
        cleaned_text = re.sub(r"\([^)]*\)", "", text)
        cleaned_text = re.sub(r"\d[\d,]*\s*mph\b", "", cleaned_text, flags=re.IGNORECASE)
        matches = re.findall(r"\b(\d[\d,]*)\b", cleaned_text)

    nums = [int(m.replace(",", "")) for m in matches[:2]]
    vpd1 = nums[0] if len(nums) >= 1 else None
    vpd2 = nums[1] if len(nums) >= 2 else None
    return vpd1, vpd2


def _call_gemini_street_batch(
    client: genai.Client,
    batch: list[str],
    standard_format: str,
    model_name: str,
) -> dict[str, StreetMapping]:
    prompt = f"""
You are a municipal data-cleaning assistant for the City of Norman, Oklahoma.
Standardize each raw street name below to follow this target format:
{standard_format}

Rules:
- Group variants like "lindsey", "Lindsey St", "LINDSEY ST." into one consistent canonical street name.
- Preserve directional prefixes or suffixes (N, S, E, W, NW, NE, SW, SE) when appropriate for the target format.
- Do not invent new streets or guess when a value is blank, a non-street note, or ambiguous—mark confidence as "low" and explain in notes.
- Return one StreetMapping item for every input string in the list.

Raw streets:
{json.dumps(batch)}
"""

    fallback_model = "gemini-3.8-flash" if model_name != "gemini-3.8-flash" else "gemini-3.5-flash-lite"
    models_to_try = [model_name, fallback_model]

    for active_model in models_to_try:
        max_attempts = 3
        for attempt in range(1, max_attempts + 1):
            try:
                response = client.models.generate_content(
                    model=active_model,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        response_mime_type="application/json",
                        response_schema=StreetBatchResult,
                    ),
                )
                parsed = StreetBatchResult.model_validate_json(response.text)
                return {item.raw_street: item for item in parsed.mappings}
            except Exception as exc:
                msg = str(exc)
                is_transient = "503" in msg or "UNAVAILABLE" in msg or "429" in msg or "RESOURCE_EXHAUSTED" in msg
                if not is_transient:
                    raise
                if attempt < max_attempts:
                    time.sleep(2 * attempt)

    raise RuntimeError(
        f"Gemini returned 503 UNAVAILABLE across both {model_name} and {fallback_model}. Please try again in a minute."
    )


def standardize_unique_streets(
    client: genai.Client,
    unique_streets: list[str],
    standard_format: str,
    model_name: str = "gemini-3.5-flash-lite",
    batch_size: int = 60,
) -> dict[str, StreetMapping]:
    if not unique_streets:
        return {}

    combined_mappings: dict[str, StreetMapping] = {}
    for start in range(0, len(unique_streets), batch_size):
        chunk = unique_streets[start : start + batch_size]
        chunk_result = _call_gemini_street_batch(
            client=client,
            batch=chunk,
            standard_format=standard_format,
            model_name=model_name,
        )
        combined_mappings.update(chunk_result)

    return combined_mappings


def safe_sheet_name(raw_name: str, existing_names: set[str]) -> str:
    # Excel sheet names cannot exceed 31 chars or contain \ / ? * [ ] :
    base = re.sub(r"[\\/*?:\[\]]", "_", raw_name)[:28] or "Sheet"
    candidate = base
    counter = 2
    while candidate in existing_names:
        candidate = f"{base[:25]}_{counter}"
        counter += 1
    existing_names.add(candidate)
    return candidate


def to_multi_sheet_excel_bytes(cleaned_dfs: dict[str, pd.DataFrame], combine_all: bool) -> bytes:
    buffer = io.BytesIO()
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        used_names: set[str] = set()
        if combine_all:
            combined_list = []
            for label, df in cleaned_dfs.items():
                temp = df.copy()
                temp.insert(0, "source_file", label)
                combined_list.append(temp)
            combined_df = pd.concat(combined_list, ignore_index=True)
            combined_df.to_excel(writer, index=False, sheet_name="All_Cleaned_Data")
        else:
            for label, df in cleaned_dfs.items():
                sheet_title = safe_sheet_name(os.path.splitext(label)[0], used_names)
                df.to_excel(writer, index=False, sheet_name=sheet_title)
    buffer.seek(0)
    return buffer.getvalue()


def main():
    st.set_page_config(page_title="Norman Street & Volume Cleaner", layout="wide")
    st.title("Norman Street & Volume Cleaner (Pandas + Gemini)")
    st.caption("Upload one or more CSV/Excel files, pick sheets, standardize On/From/To streets, and split VPD volumes.")

    standard_format = st.sidebar.text_input(
        "Target Street Format",
        value="Title Case with standard USPS/municipal suffix (e.g., 'Lindsey St', 'W Robinson St', '36th Ave NW')",
    )
    model_name = st.sidebar.selectbox(
        "Gemini Model",
        options=["gemini-3.5-flash-lite", "gemini-3.8-flash"],
        index=0,
    )

    uploaded_files = st.file_uploader(
        "Upload one or more CSV or Excel files",
        type=["csv", "xlsx", "xls"],
        accept_multiple_files=True,
    )
    if not uploaded_files:
        st.info("Upload one or more `.csv`, `.xlsx`, or `.xls` files to get started.")
        return

    st.subheader("1. Select Sheet for Each Uploaded File")
    loaded_dfs: dict[str, pd.DataFrame] = {}
    all_columns: list[str] = []

    for f in uploaded_files:
        try:
            sheets = get_sheet_names(f)
            if len(sheets) > 1:
                chosen_sheet = st.selectbox(
                    f"Sheet for **{f.name}**",
                    options=sheets,
                    index=0,
                    key=f"sheet_{f.name}",
                )
            else:
                chosen_sheet = sheets[0]
                st.caption(f"**{f.name}** → using sheet `{chosen_sheet}`")

            df = load_file_sheet(f, chosen_sheet)
            if not df.empty:
                loaded_dfs[f.name] = df
                for col in df.columns:
                    if col not in all_columns:
                        all_columns.append(col)
            else:
                st.warning(f"{f.name} ({chosen_sheet}) is empty and will be skipped.")
        except Exception as exc:
            st.error(f"Could not read {f.name}: {exc}")

    if not loaded_dfs:
        return

    default_street_cols = [
        col for col in all_columns
        if str(col).strip().lower() in {"on", "from", "to"}
    ]

    st.subheader("2. Select Street Columns to Clean")
    street_cols = st.multiselect(
        "Street columns (e.g., On, From, To)",
        options=all_columns,
        default=default_street_cols,
    )

    st.subheader("3. Split Volume Column into vpd1 and vpd2")
    vpd_options = ["(None - skip volume split)"] + all_columns
    vpd_col = st.selectbox(
        "Column containing volume / VPD data (splits into pure numeric vpd1 and vpd2, even if a LATEST column already exists)",
        options=vpd_options,
        index=0,
    )

    if st.button("Clean Streets & Volumes", type="primary"):
        if not street_cols and vpd_col == "(None - skip volume split)":
            st.warning("Select at least one street column or a volume column first.")
            return

        mapping_dict: dict[str, StreetMapping] = {}
        trimmed_lookup: dict[tuple[str, str], pd.Series] = {}

        if street_cols:
            client = get_gemini_client()
            all_unique_streets = set()

            for fname, df in loaded_dfs.items():
                for col in street_cols:
                    if col in df.columns:
                        trimmed = clean_series_strings(df[col])
                        trimmed_lookup[(fname, col)] = trimmed
                        all_unique_streets.update(val for val in trimmed.unique() if val)

            unique_list = sorted(all_unique_streets)
            with st.spinner(
                f"Standardizing {len(unique_list)} unique street names across {len(loaded_dfs)} file(s)..."
            ):
                mapping_dict = standardize_unique_streets(
                    client=client,
                    unique_streets=unique_list,
                    standard_format=standard_format,
                    model_name=model_name,
                )

        cleaned_dfs: dict[str, pd.DataFrame] = {}

        for fname, df in loaded_dfs.items():
            cleaned_df = df.copy()

            # Apply standardized street columns
            for col in street_cols:
                if col in cleaned_df.columns:
                    trimmed = trimmed_lookup[(fname, col)]
                    cleaned_df[f"{col}_standardized"] = trimmed.map(
                        lambda x: mapping_dict[x].standardized_street if x in mapping_dict else x
                    )
                    cleaned_df[f"{col}_confidence"] = trimmed.map(
                        lambda x: mapping_dict[x].confidence if x in mapping_dict else ("high" if x == "" else "low")
                    )
                    cleaned_df[f"{col}_notes"] = trimmed.map(
                        lambda x: mapping_dict[x].notes if x in mapping_dict else ""
                    )

            # Always split the selected volume column into pure numeric vpd1 & vpd2 (vpd2 = NaN when only 1 number)
            if vpd_col != "(None - skip volume split)" and vpd_col in cleaned_df.columns:
                raw_vpd_series = cleaned_df[vpd_col]
                if isinstance(raw_vpd_series, pd.DataFrame):
                    raw_vpd_series = raw_vpd_series.iloc[:, 0]

                vpd_pairs = raw_vpd_series.apply(
                    lambda v: extract_vpd_pair(v) if not isinstance(v, (list, tuple, dict)) else (None, None)
                )

                def to_nullable_int(val):
                    if val is None or (isinstance(val, float) and pd.isna(val)) or val is pd.NA:
                        return pd.NA
                    try:
                        return int(float(str(val).replace(",", "").strip()))
                    except (ValueError, TypeError):
                        return pd.NA

                vpd1_clean = [
                    to_nullable_int(pair[0] if isinstance(pair, (tuple, list)) and len(pair) >= 1 else None)
                    for pair in vpd_pairs
                ]
                vpd2_clean = [
                    to_nullable_int(pair[1] if isinstance(pair, (tuple, list)) and len(pair) >= 2 else None)
                    for pair in vpd_pairs
                ]

                cleaned_df["vpd1"] = pd.Series(vpd1_clean, index=cleaned_df.index, dtype="Int64")
                cleaned_df["vpd2"] = pd.Series(vpd2_clean, index=cleaned_df.index, dtype="Int64")

                # Compute max_vpd across vpd1, vpd2, and any existing 'latest' column
                volume_check_cols = ["vpd1", "vpd2"]
                for col in cleaned_df.columns:
                    if str(col).strip().lower() == "latest":
                        latest_series = cleaned_df[col]
                        if isinstance(latest_series, pd.DataFrame):
                            latest_series = latest_series.iloc[:, 0]
                        extracted_latest = latest_series.astype(str).str.replace(",", "", regex=False).str.extract(r"(\d+)")[0]
                        cleaned_df["_latest_num"] = pd.Series(
                            [to_nullable_int(x) for x in extracted_latest],
                            index=cleaned_df.index,
                            dtype="Int64",
                        )
                        volume_check_cols.append("_latest_num")

                cleaned_df["max_vpd"] = cleaned_df[volume_check_cols].max(axis=1).astype("Int64")
                if "_latest_num" in cleaned_df.columns:
                    cleaned_df.drop(columns=["_latest_num"], inplace=True)

            cleaned_dfs[fname] = cleaned_df

        st.session_state["cleaned_dfs"] = cleaned_dfs

    if "cleaned_dfs" in st.session_state:
        cleaned_dfs = st.session_state["cleaned_dfs"]

        st.subheader("4. Review Cleaned Data")
        file_keys = list(cleaned_dfs.keys())
        if not file_keys:
            st.info("No cleaned data available to preview.")
            return

        current_selection = st.session_state.get("preview_file_select")
        default_idx = file_keys.index(current_selection) if current_selection in file_keys else 0

        preview_file = st.selectbox(
            "Preview cleaned file",
            options=file_keys,
            index=default_idx,
            key="preview_file_select",
        )
        preview_df = cleaned_dfs.get(preview_file, cleaned_dfs[file_keys[0]])

        conf_cols = [c for c in preview_df.columns if c.endswith("_confidence")]
        if conf_cols:
            needs_review = preview_df[conf_cols].ne("high").any(axis=1).sum()
            if needs_review > 0:
                st.warning(f"{needs_review} row(s) in **{preview_file}** have medium or low confidence—check `*_notes`.")

        st.dataframe(preview_df.head(50), use_container_width=True)

        st.subheader("5. Download Cleaned Output")
        combine_all = st.checkbox(
            "Combine all uploaded files into a single master table (adds a `source_file` column)",
            value=False,
        )

        col1, col2 = st.columns(2)
        with col1:
            excel_bytes = to_multi_sheet_excel_bytes(cleaned_dfs, combine_all=combine_all)
            st.download_button(
                label="Download Cleaned Excel (.xlsx)",
                data=excel_bytes,
                file_name="norman_cleaned_streets_volumes.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            )
        with col2:
            if combine_all:
                combined_csv_df = pd.concat(
                    [df.assign(source_file=name) for name, df in cleaned_dfs.items()],
                    ignore_index=True,
                )
            else:
                combined_csv_df = preview_df
            csv_bytes = combined_csv_df.to_csv(index=False).encode("utf-8")
            st.download_button(
                label=f"Download CSV ({'Combined' if combine_all else preview_file})",
                data=csv_bytes,
                file_name="norman_cleaned_streets_volumes.csv",
                mime="text/csv",
            )


if __name__ == "__main__":
    main()
