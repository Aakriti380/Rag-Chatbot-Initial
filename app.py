import os
import chromadb
from google import genai
from dotenv import load_dotenv

# 1. Load environment variables and initialize Gemini API Client
load_dotenv()
api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise ValueError("Error: GEMINI_API_KEY is not set in the .env file.")

ai_client = genai.Client(api_key=api_key)


# 2. File Reading & Custom Chunking Logic
def load_and_chunk_file(file_path, chunk_size=400, chunk_overlap=80):
    """
    Reads a local text file and splits it into manageable text chunks
    using a sliding window overlap to maintain continuity and context.
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Error: The knowledge file '{file_path}' was not found. Please create it first.")

    print(f"Reading knowledge data from '{file_path}'...")
    with open(file_path, "r", encoding="utf-8") as f:
        raw_text = f.read()

    # If the file text length is within chunk size limits, return it immediately as a single chunk
    if len(raw_text) <= chunk_size:
        return [raw_text]

    chunks = []
    start = 0
    text_length = len(raw_text)

    # Core loop for custom sliding window chunking
    while start < text_length:
        end = start + chunk_size
        chunk = raw_text[start:end]
        chunks.append(chunk.strip())
        # Slide the window forward while retaining the requested overlap characters
        start += (chunk_size - chunk_overlap)

    return chunks


# 3. Vector Database Storage Configuration (Using Chroma DB Client)
chroma_client = chromadb.PersistentClient(path="./my_rag_db")
collection = chroma_client.get_or_create_collection(name="file_knowledge_base")

DATA_FILE = "data.txt"

try:
    knowledge_chunks = load_and_chunk_file(DATA_FILE, chunk_size=500, chunk_overlap=100)

    # Index the chunks only if the database collection is currently empty
    if collection.count() == 0:
        print(f"Database is empty. Indexing a total of {len(knowledge_chunks)} text chunks...")
        doc_ids = [f"chunk_{i}" for i in range(len(knowledge_chunks))]
        metadata_list = [{"source": DATA_FILE} for _ in range(len(knowledge_chunks))]

        collection.add(
            documents=knowledge_chunks,
            metadatas=metadata_list,
            ids=doc_ids
        )
        print("Database indexing complete! Vector assets successfully saved to local storage.")
    else:
        print(f"Database ready! Currently loaded with {collection.count()} active knowledge chunks.")

except FileNotFoundError as e:
    print(e)
    print("\n[NOTE]: Using temporary fallback text for testing purposes...")
    knowledge_chunks = ["Default dummy context: Project Orion uses React and Node.js."]


# 4. Retrieval Phase: Extract matching text contexts from Chroma DB
def retrieve_context(user_query, num_results=2):
    if collection.count() == 0:
        return ""

    results = collection.query(
        query_texts=[user_query],
        n_results=num_results
    )
    flat_chunks = results['documents'][0]
    return "\n".join(flat_chunks)


# 5. Generation Phase: Augment input query and infer response via LLM
def ask_rag_bot(query):
    retrieved_context = retrieve_context(query)

    if not retrieved_context:
        return "No corresponding context data found in the internal database system."

    # Strict system architecture prompt instructions
    system_prompt = (
        "You are a professional project assistant. Your task is to answer the user's question using ONLY the facts provided in the Context below.\n"
        "CRITICAL RULES:\n"
        "1. You must respond strictly in fluent, professional English.\n"
        "2. If the answer is not explicitly contained within the provided context, strictly say: 'I could not find information about this in the database.' Do not invent or hallucinate facts.\n\n"
        f"Context:\n{retrieved_context}\n\n"
        f"Question: {query}\n"
        "Answer:"
    )

    response = ai_client.models.generate_content(
        model='gemini-2.5-flash',
        contents=system_prompt,
    )
    return response.text


# --- Interactive Runtime Execution Loop ---
if __name__ == "__main__":
    print("\n=============================================")
    print("Custom RAG Bot Active (No Framework Architecture)")
    print("=============================================")
    print("Type 'exit' or 'quit' to terminate the program.\n")

    while True:
        user_input = input("Your Question: ")
        if user_input.lower() in ['exit', 'quit']:
            print("Session terminated. Goodbye!")
            break

        if not user_input.strip():
            continue

        bot_response = ask_rag_bot(user_input)
        print(f"Bot: {bot_response}\n")
        print("-" * 45)








