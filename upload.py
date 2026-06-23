from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_qdrant import QdrantVectorStore
from langchain_core.documents import Document

file_path = ""
reader = PdfReader(file_path)
text = ""
for page in reader.pages:
    text += page.extract_text()

text_splitter = RecursiveCharacterTextSplitter(chunk_size=2000, chunk_overlap=100)
doc = Document(page_content=text)
documents = text_splitter.split_documents([doc])
print(len(documents))

#embeddin model 
from langchain_huggingface import HuggingFaceEmbeddings

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

#vector store
api_key = ""

url=""

qdrant = QdrantVectorStore.from_documents(
    documents,
    embeddings,
    url=url,
    api_key=api_key,
    collection_name="research_papers_v2",
)