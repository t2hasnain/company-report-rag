from pathlib import Path
import fitz  # PyMuPDF

PDF_PATH = Path("document/NYSE_RHT_2019.pdf")
OUTPUT_PATH = Path("output/extracted_text.txt")


def extract_pdf_text(pdf_path: Path) -> str:
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    pages_text = []

    with fitz.open(pdf_path) as pdf:
        total_pages = len(pdf)
        print(f"PDF opened: {pdf_path.name}")
        print(f"Pages found: {total_pages}")

        for page_number, page in enumerate(pdf, start=1):
            text = page.get_text("text").strip()

            pages_text.append(
                f"\n\n--- Page {page_number} ---\n\n{text}"
            )

            print(f"Extracted page {page_number}/{total_pages}")

    return "\n".join(pages_text)


def main():
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    extracted_text = extract_pdf_text(PDF_PATH)
    OUTPUT_PATH.write_text(extracted_text, encoding="utf-8")

    print("\nExtraction complete.")
    print(f"Saved to: {OUTPUT_PATH}")
    print(f"Characters extracted: {len(extracted_text):,}")


if __name__ == "__main__":
    main()