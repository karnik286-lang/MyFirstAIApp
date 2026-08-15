import streamlit as st
import os
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate

# Configure the Streamlit page
st.set_page_config(page_title="Document QA System", layout="centered")
st.title("📄 Chat with Your Document")

# Input for OpenAI API Key
api_key = st.sidebar.text_input("Enter OpenAI API Key", type="password")

if api_key:
    os.environ["OPENAI_API_KEY"] = api_key

    # File uploader widget
    uploaded_file = st.file_uploader("Upload a PDF document", type=["pdf"])

    if uploaded_file:
        # Save uploaded file temporarily to disk
        temp_file_path = f"temp_{uploaded_file.name}"
        with open(temp_file_path, "wb") as f:
            f.write(uploaded_file.getbuffer())

        st.success("Document uploaded successfully! Processing...")

        # 1. Load the document text
        loader = PyPDFLoader(temp_file_path)
        docs = loader.load()

        # 2. Split text into manageable chunks
        text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
        splits = text_splitter.split_documents(docs)

        # 3. Create vector embeddings and store them in a local Chroma DB
        embeddings = OpenAIEmbeddings()
        vectorstore = Chroma.from_documents(documents=splits, embedding=embeddings)
        retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

        # 4. Set up the LLM and the QA Prompt
        llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
        
        system_prompt = (
            "You are an assistant for question-answering tasks. "
            "Use the following pieces of retrieved context to answer "
            "the question. If you don't know the answer, say that you "
            "don't know.\n\n"
            "{context}"
        )
        prompt = ChatPromptTemplate.from_messages([
            ("system", system_prompt),
            ("human", "{input}"),
        ])

        # 5. Create the QA chain
        question_answer_chain = create_stuff_documents_chain(llm, prompt)
        rag_chain = create_retrieval_chain(retriever, question_answer_chain)

        st.info("Ready! Ask your questions below.")

        # User question input
        user_question = st.text_input("Ask something about the document:")

        if user_question:
            with st.spinner("Searching document and generating answer..."):
                # Get response from the chain
                response = rag_chain.invoke({"input": user_question})
                
                # Display the answer
                st.subheader("Answer:")
                st.write(response["answer"])

        # Clean up the temporary file
        if os.path.exists(temp_file_path):
            os.remove(temp_file_path)
else:
    st.warning("Please enter your OpenAI API key in the sidebar to begin.")
