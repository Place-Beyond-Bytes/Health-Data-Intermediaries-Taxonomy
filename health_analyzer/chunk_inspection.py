import pandas as pd

def split_into_chunks(text: str, chunk_size: int = 22000):
    """Split text into fixed-size chunks."""
    return [text[i:i+chunk_size] for i in range(0, len(text), chunk_size)]

def save_company_chunks_to_csv(raw_csv_file: str, company_name: str, output_csv: str, chunk_size: int = 22000):
    # Load CSV
    df = pd.read_csv(raw_csv_file)

    # Find company row
    company_row = df[df['company_name'].str.lower() == company_name.lower()]
    if company_row.empty:
        print(f"❌ Company '{company_name}' not found in {raw_csv_file}")
        return

    raw_text = company_row.iloc[0].get("raw_markdown", "")
    if not raw_text:
        print(f"⚠️ No raw_markdown text available for '{company_name}'")
        return

    # Split text into chunks
    chunks = split_into_chunks(raw_text, chunk_size)

    # Create DataFrame with chunks
    chunk_data = []
    for i, chunk in enumerate(chunks, 1):
        chunk_data.append({
            "company_name": company_name,
            "chunk_id": i,
            "chunk_length": len(chunk),
            "chunk_text": chunk
        })

    chunk_df = pd.DataFrame(chunk_data)

    # Save to CSV
    chunk_df.to_csv(output_csv, index=False, encoding="utf-8")
    print(f"✅ Saved {len(chunks)} chunks for '{company_name}' to {output_csv}")

    return chunk_df

if __name__ == "__main__":
    # Example usage
    raw_csv_file = "outputs/5_companies_crawled.csv"
    company_name = "BCB Medical"
    output_csv = "outputs/BCB_medical_chunks.csv"

    save_company_chunks_to_csv(raw_csv_file, company_name, output_csv)