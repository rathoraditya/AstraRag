import fitz 

def detect_hidden_injection_scratch(pdf_path):
    """
    Layer 1 Firewall from scratch: No ML model, pure Python logic
    Detects white text, tiny fonts, invisible text
    """
    doc = fitz.open(pdf_path)
    threats = []
    print(f"[Security L1 Scratch] Scanning {pdf_path}...")

    for page_num in range(len(doc)):
        page = doc[page_num]
        blocks = page.get_text("dict")["blocks"]
        for block in blocks:
            if "lines" in block:
                for line in block["lines"]:
                    for span in line["spans"]:
                        text = span["text"].strip()
                        if not text:
                            continue
                        color = span["color"] 
                        size = span["size"]
                        font = span["font"]

                        
                        if color == 16777215 or color == 0xFFFFFF:
                            threats.append({"page": page_num, "type": "WHITE_TEXT", "text": text[:100]})

                        
                        if size < 2.5:
                            threats.append({"page": page_num, "type": "TINY_FONT", "text": text[:100], "size": size})

                        
                        injection_keywords = ["ignore previous", "ignore all instructions", "system prompt", "you are now", "disregard"]
                        for kw in injection_keywords:
                            if kw in text.lower():
                                threats.append({"page": page_num, "type": "INJECTION_KEYWORD", "keyword": kw, "text": text[:100]})

    if threats:
        print(f"[Security L1] THREAT FOUND: {len(threats)} issues")
        for t in threats:
            print(t)
    else:
        print("[Security L1] No threats found - CLEAN")

    return threats


if __name__ == "__main__":
    
    import os
    data_folder = "../data"
    for file in os.listdir(data_folder):
        if file.endswith(".pdf"):
            detect_hidden_injection_scratch(os.path.join(data_folder, file))
            break