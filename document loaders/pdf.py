from langchain_community.document_loaders import PyPDFLoader

data = PyPDFLoader("document loaders/GRU.pdf")

docs = data.load()
print(docs)
print(len(docs))
#to see last documnet
print(docs[14])