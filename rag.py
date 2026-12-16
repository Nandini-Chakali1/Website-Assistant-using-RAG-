
# libraries
from uuid import uuid4                      # assign a unique id to each chunk of data
from dotenv import load_dotenv              # to load the API key from .env
from pathlib import Path
from langchain_community.document_loaders import WebBaseLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter   # used for chunking the data
from langchain_groq import ChatGroq
from langchain_chroma import Chroma
from langchain_huggingface.embeddings import HuggingFaceEmbeddings

# Initialization (LLM, Vector db)
load_dotenv()   # load GROQ_API_KEY from the .env file

CHUNK_SIZE = 1000       # each chunk will be about 1000 characters
CHUNK_OVERLAP = 100     # 100 characters are common between neighbouring chunks
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"   # converts text to vectors

# __file__ works in a .py file; in a Jupyter notebook it doesn't exist, so use the current folder
try:
    BASE_DIR = Path(__file__).parent     # folder that contains this script
except NameError:
    BASE_DIR = Path.cwd()                # current working directory (notebook)

# resources folder, then vectorstore subfolder inside it
VECTORSTORE_DIR = BASE_DIR / "resources" / "vectorstore"
COLLECTION_NAME = "web_assistant"

llm = None
vector_store = None


# Initialize the LLM & vector database
def initialize_components():
    global llm, vector_store

    if llm is None:
        llm = ChatGroq(
            model="openai/gpt-oss-120b",
            temperature=0.2,        # low temperature = answers stay close to the retrieved text
            max_tokens=1000         # generate at most 1000 tokens for each query
        )

    if vector_store is None:
        embeddings = HuggingFaceEmbeddings(
            model_name=EMBEDDING_MODEL
        )

        # Initialize the vector database
        vector_store = Chroma(
            collection_name=COLLECTION_NAME,
            embedding_function=embeddings,          # converts text to vectors
            persist_directory=str(VECTORSTORE_DIR)  # keeps the data on disk even after the app is closed
        )


# This function processes the data:
# 1. retrieve the unstructured data from the website
# 2. chunk the data
# 3. embedding: convert the chunks to vectors
# 4. store the vectors in ChromaDB

def process_urls(urls):
    urls = [url.strip() for url in urls if url and url.strip()]
    if not urls:
        yield "Please enter at least one valid webpage URL."
        return

    # yield is similar to return, but the function continues from the same place next time
    # (with return, the function ends and has to start again from the top)
    yield "Initializing the components..."     # progress message shown on screen
    initialize_components()                    # LLM and vector database are initialized

    # remove old data so the same chunks are not stored again on every run
    # (delete this line if you want to keep data from earlier URLs)
    vector_store.reset_collection()

    yield "Loading data from the URLs..."
    try:
        loader = WebBaseLoader(web_paths=urls)
        documents = loader.load()
    except Exception as e:
        yield f"Could not load the URLs: {e}"
        return

    yield "Chunking the data..."
    splitter = RecursiveCharacterTextSplitter(
        # "\n\n": paragraph, "\n": new line, ".": end of sentence, " ": word, "": single character (last fallback)
        separators=["\n\n", "\n", ".", " ", ""],   # makes the chunking meaningful
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP
    )

    docs = splitter.split_documents(documents)

    if not docs:
        yield "No readable content was found on the provided URLs."
        return

    yield "Embedding the chunks and storing them in ChromaDB..."
    # create a unique ID for every chunk using a list comprehension
    # number of IDs = number of chunks in docs
    ids = [str(uuid4()) for _ in range(len(docs))]
    vector_store.add_documents(docs, ids=ids)

    yield "Data stored successfully in ChromaDB."


    # 1 retirive the data from the chromodb database for query
    # 2 send query + chromdb data will be send to llm
    # 3 reply the answer 

def generate_answer(query):
    if not vector_store:  # checiking if the vector database is empty
        raise RuntimeError("Vector database is Empty")

    # retrive the data from the vector database
    retriever = vector_store.as_retriever() # created object for retriver data
    docs =  retriever.invoke(query) # invoking retriving data base upon the query


    # combine all chunks together
    # .join() will help to join multiple strings
    # "\n\n" : double new line : paragraph : every chunks will be join  after 2 new lines
    # doc.page_content : doc can containe  many information page_content will retrive only text
    # take every sub document chunk amd combine together

    total_content = "\n\n".join([doc.page_content for doc in docs])

    # combine the data and query in a llm prompt
    prompt = f"""
                you are a heplful document analyzer and assistant.
                Answer the Query in One line.
                I am sharing below Query as well as Data.
                Dont' Hallucinate, just give the answer from the share document.
                If you don't answer then simply reply i don't know

                Query: {query}
                Document : {total_content}
"""
    response = llm.invoke(prompt)
    return response.content.strip()


