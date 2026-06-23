from langchain_qdrant import QdrantVectorStore

#embedding model 
from langchain_huggingface import HuggingFaceEmbeddings

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

question= input("What is your question? ")

#vector store
api_key = ""
url=""

qdrant = QdrantVectorStore.from_existing_collection(
    embedding=embeddings,
    collection_name="research_papers_v2",
    url=url,
    api_key=api_key
)

results = qdrant.similarity_search(
    question, k=10
)
# for res in results:
#     print(f"******************* {res.page_content}  *******************")

prompt = f"""
question: {question}
retreive: {results}
answer this question
"""

print("Qdrant chunks collected successfully. Now sending to LLM for summarization...")

groq_api_key=""

from groq import Groq

client = Groq(api_key=groq_api_key)

chat_completion = client.chat.completions.create(
    messages=[
        # Set an optional system message. This sets the behavior of the
        # assistant and can be used to provide specific instructions for
        # how it should behave throughout the conversation.
        {
            "role": "system",
            "content": "You are a helpful assistant. Based on the user question you have to summarize the related chunks and don't give any other answer other than related chunks. If the question and the relevant chunks are not similar don't reply anything"
        },
        # Set a user message for the assistant to respond to.
        {
            "role": "user",
            "content": prompt,
        }
    ],

    # The language model which will generate the completion.
    model="llama-3.3-70b-versatile"
)

# Print the completion returned by the LLM.
print(chat_completion.choices[0].message.content)