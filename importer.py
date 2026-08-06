import requests

pdfs = {
    "apple": "https://s2.q4cdn.com/470004039/files/doc_earnings/2024/q4/filing/10-Q4-2024-As-Filed.pdf",
    "jpmorgan": "https://www.jpmorganchase.com/content/dam/jpmc/jpmorgan-chase-and-co/investor-relations/documents/quarterly-earnings/2023/4th-quarter/corp-10k-2023.pdf",
}

headers = {"User-Agent": "Kushagra kushagrabhargava93@gmail.com"}

for name, url in pdfs.items():
    r = requests.get(url, headers=headers)
    if len(r.content) > 100000:
        with open(f"{name}_10k.pdf", "wb") as f:
            f.write(r.content)
        print(f"{name}: {len(r.content)//1024} KB ✓")
    else:
        print(f"{name}: FAILED")