import fitz 
import os
import re

class ScratchIngestion:
    def __init__(self, data_path="../data"):
        self.data_path = data_path

    def extract_from_pdf_scratch(self, pdf_path):
        """
        From scratch: We open PDF, read each page's dictionary,
        extract spans with their coordinates. No LangChain.
        """
        doc = fitz.open(pdf_path)
        full_text = ""
        pages_data = []

        for page_num in range(len(doc)):
            page = doc[page_num]
            
            text = page.get_text("text")
            full_text += text + "\n"

            
            blocks = page.get_text("dict")["blocks"]
            pages_data.append({
                "page": page_num,
                "text": text,
                "blocks": blocks,
                "char_count": len(text)
            })
            print(f"[Ingestion] Page {page_num}: {len(text)} chars extracted")

        print(f"[Ingestion] Total extracted from {pdf_path}: {len(full_text)} chars")
        return full_text, pages_data

    def clean_text_scratch(self, text):
        """From scratch cleaning, no library"""
        
        text = re.sub(r'\s+', ' ', text)
        text = re.sub(r'\n{3,}', '\n\n', text)
        return text.strip()

    def chunk_text_scratch(self, text, chunk_size=500, overlap=50):
        """
        From scratch chunking: No RecursiveCharacterTextSplitter.
        We split by words.
        """
        words = text.split()
        chunks = []
        start = 0
        while start < len(words):
            end = start + chunk_size
            chunk = " ".join(words[start:end])
            chunks.append(chunk)
            start = end - overlap 
        print(f"[Chunker] Created {len(chunks)} chunks (size={chunk_size}, overlap={overlap})")
        return chunks


if __name__ == "__main__":
    ing = ScratchIngestion()
    
    data_folder = "../data"
    for file in os.listdir(data_folder):
        if file.endswith(".pdf"):
            pdf_path = os.path.join(data_folder, file)
            text, pages = ing.extract_from_pdf_scratch(pdf_path)
            cleaned = ing.clean_text_scratch(text)
            chunks = ing.chunk_text_scratch(cleaned)
            print(f"\nFirst chunk preview:\n{chunks[0][:300]}...")
            break