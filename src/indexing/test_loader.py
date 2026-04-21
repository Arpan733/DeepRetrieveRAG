from langchain_community.document_loaders import PyPDFLoader

loader = PyPDFLoader("data/documents/Artificial_intelligence.pdf")
pages = loader.load()

print(f"Loaded {len(pages)} pages")
print(pages[0].page_content[:300])