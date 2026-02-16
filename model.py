from langchain_community.document_loaders import PyPDFLoader, DirectoryLoader
from langchain.prompts import PromptTemplate
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_community.llms import CTransformers
from langchain.chains import RetrievalQA
import chainlit as cl

DB_FAISS_PATH = 'vectorstore/db_faiss'


custom_prompt_template = """Use the following pieces of information to answer the user's question.
If you don't know the answer, just say that you don't know, don't try to make up an answer.

Context: {context}
Question: {question}

Only return the helpful answer below and nothing else.
Helpful answer:
"""

def set_custom_prompt():
    return PromptTemplate(
        template=custom_prompt_template,
        input_variables=['context', 'question']
    )

def load_llm():
    llm = CTransformers(
        model="TheBloke/Llama-2-7B-Chat-GGML",
        model_type="llama",
        max_new_tokens=256,   
        context_length=1024,   
        temperature=0.3
    )
    return llm

def retrieval_qa_chain(llm, prompt, db):
    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type='stuff',  
        retriever=db.as_retriever(search_kwargs={'k': 1}),  
        return_source_documents=True,
        chain_type_kwargs={'prompt': prompt}
    )
    return qa_chain



def load_qa_chain():
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        model_kwargs={'device': 'cpu'}
    )
    db = FAISS.load_local(DB_FAISS_PATH, embeddings, allow_dangerous_deserialization=True)
    llm = load_llm()
    prompt = set_custom_prompt()
    qa = retrieval_qa_chain(llm, prompt, db)
    return qa

qa_chain_global = load_qa_chain()


@cl.on_chat_start
async def start():
    msg = cl.Message(content="Hi, Welcome to Medical Bot. What is your query?")
    await msg.send()
    cl.user_session.set("chain", qa_chain_global)

@cl.on_message
async def main(message: cl.Message):
    chain = cl.user_session.get("chain")


    cb = cl.AsyncLangchainCallbackHandler(
        stream_final_answer=True,
        answer_prefix_tokens=["FINAL", "ANSWER"]
    )

    res = await chain.acall(message.content, callbacks=[cb])

    full_text = res["result"]
    helpful_answer = full_text.split("Unhelpful answers:")[0].strip()

    if not hasattr(main, "already_sent"):
        main.already_sent = set()

    if helpful_answer not in main.already_sent:
        await cl.Message(content=helpful_answer).send()
        main.already_sent.add(helpful_answer)
