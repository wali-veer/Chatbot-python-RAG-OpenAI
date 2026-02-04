import streamlit
from PyPDF2 import PdfReader

# LangChain / OpenAI imports
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.runnables import RunnablePassthrough
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser


# -------------------------------------------------------
# CONFIGURATION
# -------------------------------------------------------

# Store your API key in environment variables in production
# Example: export OPENAI_API_KEY="sk-xxxx"
OPENAI_API_KEY = "OPENAI_API_KEY"


# -------------------------------------------------------
# STREAMLIT UI — DOCUMENT UPLOAD
# -------------------------------------------------------

streamlit.header(" PDF-Powered ChatBot")

with streamlit.sidebar:
    streamlit.title("Input Document Section")
    file = streamlit.file_uploader(
        "Upload any PDF and ask questions about it",
        type="pdf"
    )


# -------------------------------------------------------
# PDF INGESTION PIPELINE
# -------------------------------------------------------

if file is not None:

    # Step 1: Read the uploaded PDF and extract all text
    fileReader = PdfReader(file)
    fileText = ""

    for page in fileReader.pages:
        extracted = page.extract_text()
        if extracted:
            fileText += extracted

    # ---------------------------------------------------
    # Step 2: Split raw document text into smaller chunks
    # ---------------------------------------------------
    #
    # Chunking is required because:
    #  - LLMs have token limits
    #  - embeddings perform better on focused segments
    #  - overlap preserves context across boundaries
    #
    text_splitter = RecursiveCharacterTextSplitter(
        separators=["\n\n", "\n", " ", ""],
        chunk_size=100,
        chunk_overlap=50,
        length_function=len
    )

    fileChunks = text_splitter.split_text(fileText)

    # ---------------------------------------------------
    # Step 3: Generate embeddings for every text chunk
    # ---------------------------------------------------
    #
    # Embeddings convert text into vectors that capture
    # semantic meaning. These are later used for
    # similarity search inside the vector database.
    #
    embeddings = OpenAIEmbeddings(
        model="text-embedding-3-small",
        openai_api_key=OPENAI_API_KEY
    )

    # ---------------------------------------------------
    # Step 4: Store embeddings in FAISS vector index
    # ---------------------------------------------------
    #
    # FAISS enables fast nearest-neighbor search over
    # high-dimensional vectors.
    #
    vector_store = FAISS.from_texts(fileChunks, embeddings)

    retriever = vector_store.as_retriever()

    # ---------------------------------------------------
    # Step 5: Initialize the LLM (OpenAI GPT-4o)
    # ---------------------------------------------------

    llm = ChatOpenAI(
        model="gpt-4o",
        temperature=0,
        max_tokens=100,
        openai_api_key=OPENAI_API_KEY
    )

    # ---------------------------------------------------
    # Step 6: Prompt Template
    # ---------------------------------------------------
    #
    # This system prompt strictly constrains the model
    # to answer ONLY using retrieved PDF context.
    # This helps prevent hallucinations.
    #
    prompt = ChatPromptTemplate.from_messages([
        ("system",
         "You are a helpful assistant that answers questions strictly "
         "based on the provided context from the PDF document. "
         "Only answer questions using information from the context below. "
         "If the question cannot be answered using the context, respond with: "
         "'Sorry, I can only respond to the prompts related to the uploaded PDF document.'\n\n"
         "Context:\n{context}"),
        ("human", "{question}")
    ])

    # ---------------------------------------------------
    # Helper: Format retrieved documents into plain text
    # ---------------------------------------------------

    def format_docs(docs):
        return "\n\n".join([doc.page_content for doc in docs])

    # ---------------------------------------------------
    # Step 7: LCEL Chain (Retriever → Prompt → LLM → Output)
    # ---------------------------------------------------

    chain = (
        {"context": retriever | format_docs,
         "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )

    # ---------------------------------------------------
    # USER INPUT + RESPONSE
    # ---------------------------------------------------

    user_prompt = streamlit.text_input("Enter your prompt here!")

    if user_prompt:
        response = chain.invoke(user_prompt)

        streamlit.subheader("Answer")
        streamlit.write(response)
