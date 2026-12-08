from langchain_community.document_loaders import WebBaseLoader

url = "https://www.oneplus.in/oneplus-nord-5?sku=5011113182&utm_source=chatgpt.com"
data = WebBaseLoader(url)

docs = data.load()

print(docs[0].page_content)