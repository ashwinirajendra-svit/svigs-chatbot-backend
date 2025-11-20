# import flask dependencies
from flask import Flask, request, make_response, jsonify
import os
#import openai
from openai import OpenAI, OpenAIError, RateLimitError

import logging
from langchain_community.document_loaders import UnstructuredWordDocumentLoader, UnstructuredPDFLoader
from langchain_community.document_loaders import UnstructuredHTMLLoader, UnstructuredCSVLoader, UnstructuredEmailLoader
from langchain_community.document_loaders import UnstructuredCSVLoader, UnstructuredExcelLoader, UnstructuredImageLoader
from langchain_community.document_loaders import UnstructuredHTMLLoader, UnstructuredPowerPointLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma

import chromadb
import datetime
from chromadb import PersistentClient
from typing import List

from langchain_openai import ChatOpenAI
from langchain_openai import OpenAIEmbeddings

# import google.generativeai as genai
# from typing import List

# initialize the flask app
app = Flask(__name__)

list_of_questions = []

# default route
@app.route('/')
def index():
	return 'Hello World v3!'


# Configure logging
#logging.basicConfig(level=logging.ERROR)

from secret_key import openapi_key
os.environ['OPENAI_API_KEY'] = openapi_key
# set openai key for direct openai usage
#openai.api_key = os.environ.get("OPENAI_API_KEY")

# create a client once (reuse)
openai_client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))

# Constants
cwd = os.getcwd()
STORY_FOLDER_PATH = cwd+"/inputdocs/"
#MODEL_NAME = "gpt-3.5-turbo"
MODEL_NAME = "gpt-4o-mini"
EMBEDDING_MODEL = "text-embedding-3-small"
PERSIST_DIRECTORY = "./chroma_db_svit"
COLLECTION_NAME = "svit_collection"


# Declare the LLM insance and embedding instance
llm = ChatOpenAI(model_name=MODEL_NAME,
                     temperature=0.6,
                     max_tokens=1024)
embedding = OpenAIEmbeddings(model=EMBEDDING_MODEL)


# at module top
_cached_vectordb = None

def get_vectordb():
    global _cached_vectordb
    if _cached_vectordb is None:
        _cached_vectordb = load_chunk_persist_pdf()
    return _cached_vectordb

def get_similar_docs(query: str, vector_db):
    """Fetches similar text from the vector db"""
    # vector_db.similarity_search_with_score typically returns list[(Document, score)]
    try:
        #for testing
        #return vector_db.similarity_search_with_score(query, k=1)
        return vector_db.similarity_search_with_score(query, k=3)
    except RateLimitError as e:
        logging.exception("OpenAI RateLimitError while embedding query: %s", e)
        return []
    except OpenAIError as e:
        logging.exception("OpenAI API error while embedding query: %s", e)
        return []
    except Exception as e:
        logging.exception("Unexpected error during similarity search: %s", e)
        return []


# Loads the doc files, if existing, to the database and returns the vector database instance
# If there are no new files, it loads the existing vector database instance and returns it
def load_chunk_persist_pdf() -> Chroma:
    """
    Loads the doc files, if existing, to the database and returns the vector database instance.
    If there are no new files, it loads the existing vector database instance and returns it.
    """

    filesProvided = False
    filesToLoad = False
    documents = []
    vectordb = None  # ensure vectordb is always defined

    #print("Inside load_chunk_persist_pdf()")
    # If there is at least one file to load, parses the DOCX file and loads it to the documents array

    # Ensure the input folder exists
    if not os.path.exists(STORY_FOLDER_PATH):
        os.makedirs(STORY_FOLDER_PATH, exist_ok=True)

    if os.listdir(STORY_FOLDER_PATH) == []:
        #print("No files found in the directory.")
        filesProvided = False
    else:
        filesProvided = True
        #print("Some files found in the directory.")

    # Create a single PersistentClient instance (reuse inside loop)
    client = PersistentClient(path=PERSIST_DIRECTORY)

    if filesProvided == True:
        # Track whether any file matched known loaders
        any_file_matched = False

        for file in os.listdir(STORY_FOLDER_PATH):
            loader = None
            filex_path = os.path.join(STORY_FOLDER_PATH, file)

            if file.endswith('.pdf'):
                print(f"Loading File: {filex_path}")
                loader = UnstructuredPDFLoader(filex_path)
            elif file.endswith('.docx'):
                print(f"Loading File: {filex_path}")
                loader = UnstructuredWordDocumentLoader(filex_path)
            elif file.endswith('.csv'):
                #print(f"Loading File: {filex_path}")
                loader = UnstructuredCSVLoader(filex_path)
            elif file.endswith('.pptx'):
                #print(f"Loading File: {filex_path}")
                loader = UnstructuredPowerPointLoader(filex_path)
            elif file.endswith('.html'):
                #print(f"Loading File: {filex_path}")
                loader = UnstructuredHTMLLoader(filex_path)
            elif file.endswith('.xlsx'):
                #print(f"Loading File: {filex_path}")
                loader = UnstructuredExcelLoader(filex_path)
            elif file.endswith('.jpg') or file.endswith('.png'):
                #print(f"Loading File: {filex_path}")
                loader = UnstructuredImageLoader(filex_path)
            elif file.endswith('.eml') or file.endswith('.msg'):
                #print(f"Loading File: {filex_path}")
                loader = UnstructuredEmailLoader(filex_path)

            if loader is not None:
                any_file_matched = True
                # There are new files to load, read the documents into chunks
                print("Loading file ....")
                try:
                    loaded_docs = loader.load()
                    documents.extend(loaded_docs)
                except Exception as e:
                    # If a loader fails for a particular file, log and continue
                    print("Failed to Load file ....")
                    logging.exception(f"Failed to load {filex_path}: {e}")

        # If any files matched known loaders, split and persist
        if any_file_matched:
            text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=80)
            try:
                chunked_documents = text_splitter.split_documents(documents)
            except Exception:
                # Fallback: if the splitter API differs, attempt a manual split (rare)
                chunked_documents = documents

            # Load all the chunked documents into the vector database
            # from_documents creates a new collection if it does not exist, else it loads the existing collection
            try:
                vectordb = Chroma.from_documents(
                    collection_name=COLLECTION_NAME,
                    documents=chunked_documents,
                    embedding=embedding,
                    persist_directory=PERSIST_DIRECTORY
                )
                vectordb.persist()
                #print("Loaded files and persisted vectordb.")
            except Exception as e:
                print("Failed to create/persist Chroma from documents")
                logging.exception(f"Failed to create/persist Chroma from documents: {e}")
                vectordb = None

        else:
            # No files matched loader extensions even though directory not empty.
            # Fall back to loading existing collection if available.
            try:
                vectordb = Chroma(
                    collection_name=COLLECTION_NAME,
                    persist_directory=PERSIST_DIRECTORY,
                    embedding_function=embedding
                )
                #print("No new loader-matched files; loaded existing vectordb.")
            except Exception as e:
                logging.exception(f"Failed to load existing Chroma collection: {e}")
                vectordb = None

    else:
        # No files to load ... returning handle to the DB
        try:
            vectordb = Chroma(
                collection_name=COLLECTION_NAME,
                persist_directory=PERSIST_DIRECTORY,
                embedding_function=embedding
            )
            #print("No files to load ... returning handle to the DB")
        except Exception as e:
            logging.exception(f"Failed to open Chroma collection: {e}")
            vectordb = None

    # Final safety: if vectordb is still None, try to initialize an empty collection handle
    if vectordb is None:
        try:
            vectordb = Chroma(
                collection_name=COLLECTION_NAME,
                persist_directory=PERSIST_DIRECTORY,
                embedding_function=embedding
            )
        except Exception as e:
            # If even this fails, raise so caller knows (or you can keep returning None)
            logging.exception(f"Critical: unable to create or load vectordb: {e}")
            raise

    #print("Leaving load_chunk_persist_pdf()")
    return vectordb


# Initializes and loads the documents to the  vector DB
# Creates the multiquery retriever and the chain
# Prints the matching documents and the response from the LLM
# Executes the chain with the input documents and the user input
def get_llm_response(user_input):
    """
    Retrieve top chunks from the vector DB, build a contextual prompt and call
    OpenAI ChatCompletion directly. This avoids depending on langchain.chains
    APIs which differ across versions.
    """

    #vector_db = load_chunk_persist_pdf()
    vector_db = get_vectordb()

    # retrieve similar docs (Document objects or strings)
    similar_docs = get_similar_docs(user_input, vector_db)

    # Build a textual context from top results
    context_parts = []
    for tup in similar_docs:
        # `tup` commonly is (Document, score)
        doc_obj = tup[0] if isinstance(tup, (list, tuple)) and len(tup) > 0 else tup
        content = getattr(doc_obj, "page_content", None)
        if content is None:
            content = str(doc_obj)
        # Optionally include metadata if you want; keep snippets reasonably sized
        snippet = content.strip()
        if len(snippet) > 2000:
            snippet = snippet[:2000] + " ... [truncated]"
        context_parts.append(snippet)

    if not context_parts:
        context_text = "No context documents found in the indexed corpus."
    else:
        context_text = "\n\n---\n\n".join(context_parts)

    # Template - same as your original intent
    prompt_template = """Use the following pieces of context to answer the question about SVIGS also called as SV IT Global Solution Pvt Ltd. The whole context provided is about SVIGS and services provided by it. 
    IMPORTANT: Provide a thorough and helpful answer which should not be more than 3-4 lines. If you don't know the answer, say you don't know — do not guess. Use the context below and explicitly cite or paraphrase it where relevant.

    {context}
    
    Question: {question}
    Answer:"""

    prompt = prompt_template.format(context=context_text, question=user_input)


    # Call OpenAI ChatCompletion (new SDK) to avoid old/removed API usage
    try:
        # Build messages: system + user prompt
        messages = [
            #{"role": "system", "content": "You are a helpful assistant."},
            {"role": "system", "content": "You are a helpful assistant. Prefer clarity and depth over brevity."},
            {"role": "user", "content": prompt}
        ]

        # Use the new OpenAI client
        completion = openai_client.chat.completions.create(
            model=MODEL_NAME,
            messages=messages,
            temperature=0.6,
            max_tokens=1024,
        )

        # New response shape: navigate carefully to the assistant text
        # `completion` is an object with `.choices[0].message["content"]` typically
        # Convert to str defensively:

        # try:
        #     response = completion.choices[0].message["content"].strip()
        # except Exception:
        #     # Fallback: stringify the object
        #     response = str(completion)

        assistant_text = extract_assistant_text(completion)
        if assistant_text:
            response = assistant_text
        else:
            # fallback friendly message + logging for debugging
            logging.error("Could not parse assistant text; full completion object: %s", completion)
            response = "Sorry — I couldn't parse the model response. Check server logs for details."


    except OpenAIError as e:
        # Handle OpenAI client errors (RateLimit, Insufficient quota, auth, etc.)
        # Log full details for debugging
        logging.exception("OpenAI API error during ChatCompletion")

        # Check message text for insufficient_quota (this is robust across SDKs)
        emsg = str(e).lower()
        if "insufficient_quota" in emsg or "quota" in emsg or "billing" in emsg:
            response = ("I couldn't call the OpenAI API because your account quota or billing "
                        "is not available. Please check your OpenAI billing & usage dashboard.")
        elif "rate limit" in emsg or "rate_limit" in emsg or "too many requests" in emsg:
            response = ("The OpenAI API is being rate-limited right now. Please try again in a moment.")
        else:
            response = f"OpenAI API error: {str(e)}"

    except Exception as e:
        # Any other unexpected exception
        logging.exception("Unexpected error while calling OpenAI ChatCompletion")
        response = f"Unexpected error calling language model: {repr(e)}"

    return response



def extract_assistant_text(completion):
    """
    Robustly extract assistant text from various response shapes.
    Returns string (possibly empty) or None on total failure.
    """
    try:
        # 1) Newer SDK object style: completion.choices[0].message.content
        choice = completion.choices[0]
        msg = getattr(choice, "message", None)

        if msg is not None:
            # msg could be an object with attribute 'content'
            content = getattr(msg, "content", None)
            if isinstance(content, str) and content.strip():
                return content.strip()

            # msg could be dict-like
            if isinstance(msg, dict):
                c = msg.get("content") or msg.get("text")
                if c:
                    return c.strip()

        # 2) Older dict-like structure: completion['choices'][0]['message']['content']
        try:
            c = completion["choices"][0]["message"]["content"]
            if c:
                return c.strip()
        except Exception:
            pass

        # 3) Fallbacks: some SDKs include 'text' on choice
        if hasattr(choice, "text") and isinstance(choice.text, str) and choice.text.strip():
            return choice.text.strip()

        # 4) Last-ditch: try to stringify but trim to avoid huge payloads
        s = str(completion)
        # shorten for readability
        return s if len(s) < 4000 else s[:4000] + " ... [truncated]"

    except Exception as e:
        logging.exception("Failed to extract assistant text from completion: %s", e)
        return None

# function for responses
def results():
    #print("####################  Inside results() ")

    # build a request object
    req = request.get_json(force=True)

    # fetch action from json
    #action = req.get('queryResult').get('action')
    user_input = req.get('queryResult').get('queryText')
    
    print("User Input: ", user_input)
    # FIX: use append not extend for strings
    list_of_questions.append(user_input)
    print("List of questions ", list_of_questions)

    # Start of LLM integration

    #print("####################  Before LLM call ", datetime.datetime.now(), user_input)

    responseText = get_llm_response(user_input)

    #print("####################  After LLM call ", datetime.datetime.now())

    return {'fulfillmentText': responseText}


# create a route for webhook
@app.route('/webhook', methods=['GET', 'POST'])
def webhook():
	# return response
	#print("####################  Returning from weebhook ")
	return make_response(jsonify(results()))

# run the app
if __name__ == '__main__':
    import os
    port = int(os.environ.get("PORT", 5000))
    app.run(host='0.0.0.0', port=port)
