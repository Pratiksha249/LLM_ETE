import os
import streamlit as st
from dotenv import load_dotenv
from langchain_community.document_loaders import TextLoader
from langchain.text_splitter import CharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain.chains import ConversationalRetrievalChain
from langchain_openai import ChatOpenAI
from langchain.memory import ConversationBufferMemory

# Load environment variables from the .env file.
load_dotenv()

# --- Part 1: Streamlit Setup and Session State ---
# This part sets up the Streamlit app and ensures that the chatbot's state
# (like its memory and chain) is kept from one run to the next.
st.set_page_config(page_title="Domain-Specific Chatbot")
st.title("Domain-Specific Chatbot")
st.caption("I'm a chatbot that answers questions from my documents. Ask me anything!")

# Initialize chat history and RAG chain in session state if they don't exist.
if "messages" not in st.session_state:
    st.session_state.messages = []

if "qa_chain" not in st.session_state:
    # 1. Document Processing and Indexing
    # This creates a sample document file if one doesn't exist.
    file_path = "your_documents.txt"
    if not os.path.exists(file_path):
        with open(file_path, "w") as f:
            f.write("The company's primary product is a self-driving widget.\n")
            f.write("This widget operates on solar power and has a battery backup.\n")
            f.write("Customer service can be reached at support@company.com.")

    loader = TextLoader(file_path)
    documents = loader.load()

    text_splitter = CharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    texts = text_splitter.split_documents(documents)

    # Get API key from environment, with a clear error if it's not set.
    api_key = os.getenv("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")
    if not api_key:
        st.error("OpenAI API key not found. Please set the OPENAI_API_KEY environment variable.")
        st.stop()

    # Step 2: Create embeddings and a FAISS index
    # We pass the api_key explicitly to the embeddings model.
    embeddings = OpenAIEmbeddings(api_key=api_key)
    
    # Create a FAISS vector store from the document chunks
    db = FAISS.from_documents(texts, embeddings)
    print("FAISS index created and ready!")

    # 2. Retrieval, Generation, and Conversation
    # We also pass the api_key explicitly to the generative model.
    llm = ChatOpenAI(temperature=0.7, api_key=api_key)
    memory = ConversationBufferMemory(
        memory_key="chat_history", return_messages=True
    )
    qa_chain = ConversationalRetrievalChain.from_llm(
        llm,
        db.as_retriever(),
        memory=memory,
        verbose=False # We set this to False to avoid clutter in the Streamlit app
    )
    st.session_state.qa_chain = qa_chain

# --- Part 2: Build the Streamlit App Interface ---
# Display past chat messages from session history on app rerun
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Handle user input from the chat box
if prompt := st.chat_input("Ask a question about the documents..."):
    # Add user message to chat history
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            # Get response from the RAG chain
            response = st.session_state.qa_chain.invoke({"question": prompt})
            full_response = response['answer']
        st.markdown(full_response)
    # Add assistant response to chat history
    st.session_state.messages.append({"role": "assistant", "content": full_response})
