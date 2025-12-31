import pandas as pd
import pdfplumber
from typing import List, Dict, Tuple

class HSNDataExtractor:
    """Extract and process HSN codes from Trade Notice PDF"""

    def __init__(self, pdf_path: str):
        self.pdf_path = pdf_path
        self.raw_data = []
        self.chapter_data: Dict[str, Dict[str, str]] = {}
        self.heading_data: Dict[str, Dict[str, str]] = {}
        self.subheading_data: Dict[str, Dict[str, str]] = {}

    def extract_from_pdf(self) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """Main extraction method - processes PDF and returns structured data"""
        print("Starting PDF extraction...")

        with pdfplumber.open(self.pdf_path) as pdf:
            for page_num, page in enumerate(pdf.pages, 1):
                print(f"Processing page {page_num}/{len(pdf.pages)}...")
                tables = page.extract_tables()

                if tables:
                    for table in tables:
                        self._process_table(table)

        print(f"Extraction complete! Found {len(self.raw_data)} HSN codes")

        # Convert to DataFrames
        hsn_df = pd.DataFrame(self.raw_data)
        chapter_df = pd.DataFrame.from_dict(self.chapter_data, orient='index').reset_index(drop=True)
        heading_df = pd.DataFrame.from_dict(self.heading_data, orient='index').reset_index(drop=True)
        subheading_df = pd.DataFrame.from_dict(self.subheading_data, orient='index').reset_index(drop=True)

        return hsn_df, chapter_df, heading_df, subheading_df

    def _process_table(self, table: List[List]):
        """Process each table from PDF"""
        for row in table:
            if not row or len(row) < 3:
                continue

            # Clean row data
            row = [cell.strip() if cell else '' for cell in row]
            self._extract_row_data(row)

    def _is_valid_code(self, code: str, length: int) -> bool:
        """Check if code is valid (numeric and correct length)"""
        return code and code.isdigit() and len(code) == length

    def _extract_row_data(self, row: List[str]):
        """Extract data from a single row based on code hierarchy"""
        chapter_col = row[0] if len(row) > 0 else ''
        hsn_col = row[1] if len(row) > 1 else ''
        description = row[2] if len(row) > 2 else ''
        export_policy = row[3] if len(row) > 3 else ''
        policy_condition = row[4] if len(row) > 4 else ''

        # Skip header rows
        if 'Chapter' in chapter_col or 'HSN' in hsn_col:
            return

        # Determine the type of code based on length
        if self._is_valid_code(hsn_col, 2):
            # 2-digit: Chapter code
            self._add_chapter(hsn_col, description)

        elif self._is_valid_code(hsn_col, 4):
            # 4-digit: Heading code
            chapter_code = hsn_col[:2]
            # Ensure parent chapter exists
            self._ensure_chapter_exists(chapter_code)
            self._add_heading(hsn_col, description, chapter_code)

        elif self._is_valid_code(hsn_col, 6):
            # 6-digit: Subheading code
            chapter_code = hsn_col[:2]
            heading_code = hsn_col[:4]
            # Ensure parent hierarchy exists
            self._ensure_chapter_exists(chapter_code)
            self._ensure_heading_exists(heading_code, chapter_code)
            self._add_subheading(hsn_col, description, heading_code, chapter_code)

        elif self._is_valid_code(hsn_col, 8):
            # 8-digit: Full HSN code
            chapter_code = hsn_col[:2]
            heading_code = hsn_col[:4]
            subheading_code = hsn_col[:6]

            # IMPORTANT: Ensure entire parent hierarchy exists
            self._ensure_chapter_exists(chapter_code)
            self._ensure_heading_exists(heading_code, chapter_code)
            self._ensure_subheading_exists(subheading_code, heading_code, chapter_code)

            self._add_hsn_code(
                hsn_col, description, export_policy,
                policy_condition, chapter_code, heading_code, subheading_code
            )

    def _ensure_chapter_exists(self, code: str):
        """Ensure chapter exists, create placeholder if not"""
        if code not in self.chapter_data:
            self._add_chapter(code, f"Chapter {code}")

    def _ensure_heading_exists(self, code: str, chapter_code: str):
        """Ensure heading exists, create placeholder if not"""
        if code not in self.heading_data:
            self._add_heading(code, f"Heading {code}", chapter_code)

    def _ensure_subheading_exists(self, code: str, heading_code: str, chapter_code: str):
        """Ensure subheading exists, create placeholder if not"""
        if code not in self.subheading_data:
            self._add_subheading(code, f"Subheading {code}", heading_code, chapter_code)

    def _add_chapter(self, code: str, description: str):
        """Add chapter data"""
        if code not in self.chapter_data:
            self.chapter_data[code] = {
                'chapter_code': code,
                'chapter_description': description
            }

    def _add_heading(self, code: str, description: str, chapter_code: str):
        """Add heading data"""
        if code not in self.heading_data:
            self.heading_data[code] = {
                'heading_code': code,
                'heading_description': description,
                'chapter_code': chapter_code
            }

    def _add_subheading(self, code: str, description: str, heading_code: str, chapter_code: str):
        """Add subheading data"""
        if code not in self.subheading_data:
            self.subheading_data[code] = {
                'subheading_code': code,
                'subheading_description': description,
                'heading_code': heading_code,
                'chapter_code': chapter_code
            }

    def _add_hsn_code(self, hsn_code: str, description: str, export_policy: str,
                      policy_condition: str, chapter_code: str, heading_code: str,
                      subheading_code: str):
        """Add full HSN code record"""
        record = {
            'chapter_code': chapter_code,
            'heading_code': heading_code,
            'subheading_code': subheading_code,
            'hsn_code': hsn_code,
            'code_description': description,
            'export_policy': export_policy,
            'policy_condition': policy_condition
        }
        self.raw_data.append(record)


def main():
    """Main execution function"""
    pdf_path = "./data/Trade_Notice_First_50_Pages.pdf"
    
    # Extract data
    extractor = HSNDataExtractor(pdf_path)
    hsn_df, chapter_df, heading_df, subheading_df = extractor.extract_from_pdf()
    
    # Save to CSV files
    hsn_df.to_csv('./data/hsn_codes_extracted.csv', index=False)
    chapter_df.to_csv('./data/chapter_data.csv', index=False)
    heading_df.to_csv('./data/heading_data.csv', index=False)
    subheading_df.to_csv('./data/subheading_data.csv', index=False)
    
    # Display summary
    print("\n" + "="*50)
    print("EXTRACTION SUMMARY")
    print("="*50)
    print(f"Total HSN Codes: {len(hsn_df)}")
    print(f"Total Chapters: {len(chapter_df)}")
    print(f"Total Headings: {len(heading_df)}")
    print(f"Total Subheadings: {len(subheading_df)}")
    
    # Validation check
    print("\n" + "="*50)
    print("VALIDATION CHECK")
    print("="*50)
    
    # Check for missing parents
    missing_subheadings = []
    for _, row in hsn_df.iterrows():
        if row['subheading_code'] not in subheading_df['subheading_code'].values:
            missing_subheadings.append(row['subheading_code'])
    
    if missing_subheadings:
        print(f"⚠️ WARNING: {len(set(missing_subheadings))} unique subheadings missing!")
        print(f"First 10: {sorted(set(missing_subheadings))[:10]}")
    else:
        print("✓ All HSN codes have valid subheading parents")
    
    print("\n" + "="*50)
    print("SAMPLE HSN CODES")
    print("="*50)
    print(hsn_df.head(10))
    
    print("\n" + "="*50)
    print("HSN DATA INFO")
    print("="*50)
    hsn_df.info()


if __name__ == "__main__":
    main()