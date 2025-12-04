import os
import datetime
import gradio as gr
import pickle
from transformers import pipeline
from langchain_community.llms import HuggingFacePipeline
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain.prompts import PromptTemplate
from langchain.chains import RetrievalQA
from langchain_text_splitters import RecursiveCharacterTextSplitter
import pandas as pd

splitter = RecursiveCharacterTextSplitter(chunk_size=1000,
                                          chunk_overlap = 200,
                                          separators=["\n\n","\n",'.',' ']
)

import re
def clean_pdf_text(text):
    if not text:
        return ''
    text = text.replace('\x00',' ')
    text = re.sub(r'-\s*\n','',text)
    text = re.sub(r'\n+',' ',text)
    text = re.sub(r'\s+',' ',text)
    text = text.strip()
    return text

import pdfplumber

def extract_pdf(filepath):
    final_text = ''
    with pdfplumber.open(filepath) as pdf:
        for i in pdf.pages:
            raw = i.extract_text()
            cleaned = clean_pdf_text(raw)
            final_text += cleaned + '\n'
        return final_text

full_text1 = extract_pdf('legal_analyser1.pdf')
full_text2 = extract_pdf('legal_analyser2.pdf')

def create_chunks(source,t,start_index =1):
    if not t.strip():
        return []

    cleaned_text = clean_pdf_text(t)
    chunks = splitter.split_text(cleaned_text)

    records = []
    for i,chunk in enumerate(chunks,start=start_index):
        records.append({
            'source':source,
            'chunk_id':f"chunk_{i}",
            'chunk_text':chunk
        })
    return records

pdf_chunks = []
pdf_chunks += create_chunks('legal_analyser1.pdf',full_text1,start_index=1)
pdf_chunks += create_chunks('legal_analyser2.pdf',full_text2,start_index=len(pdf_chunks)+1)

pdf_df = pd.DataFrame(pdf_chunks)

from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings

embedding_model = HuggingFaceEmbeddings(
    model_name = "sentence-transformers/all-MiniLM-L6-v2",
    model_kwargs = {'device':'cpu'}
    )

texts = pdf_df['chunk_text'].astype(str).tolist()
metadata = pdf_df.drop(columns = ['chunk_text']).to_dict('records')

db = FAISS.from_texts(
    texts = texts,
    embedding=embedding_model,
    metadatas=metadata
)

db.save_local('IPC_fulldata')

Password = 'Sairam@970#'

def verify_answer(pswd):
    if pswd == Password:
        return (
            gr.update(visible=True),
            gr.update(visible=True),
            gr.update(visible=True),
            gr.update(visible=True),
            'Access Granted !'
        )
    else:
        return(gr.update(visible=False),
               gr.update(visible=False),
               gr.update(visible=False),
               gr.update(visible=False),
               'Invalid credentials ! Please login with correct credentials'
        )
    
embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

db = FAISS.load_local(
    folder_path="IPC_fulldata",
    embeddings=embedding_model,
    allow_dangerous_deserialization=True
)

retriever = db.as_retriever(
    search_type="mmr",
    search_kwargs={
        "k": 10,
        "fetch_k": 50,
        "lambda_mult": 0.8
    }
)  

pipe = pipeline(
    "text2text-generation",
    model="google/flan-t5-base",
    max_new_tokens=256
)

llm = HuggingFacePipeline(pipeline=pipe)

prompt_template = '''
You are a legal expert specializing in the Indian Penal Code (IPC)
Use ONLY the information provided in the context to answer the question.
Context:
{context}
Question:
{question}
Strict Rules:
1. Do NOT guess
2. If the answer is not in the context, say "information is not available in the IPC dataset"
3. Keep your answers concise and accurate
Answer:
'''

prompt = PromptTemplate(
    input_variables=['context','question'],
    template=prompt_template
)

chain2 = RetrievalQA.from_chain_type(
    llm=llm,
    retriever=retriever,
    chain_type='stuff',
    chain_type_kwargs={'prompt': prompt}
)

def model_run(Query):
    try:
        response = chain2.invoke({'query':Query})
        if isinstance(response,dict):
            return response.get('result','')
        return str(response)

    except Exception as e:
        return f"⚠️ Error: {str(e)}"

def clear_all():
    return '',''
        
with gr.Blocks() as demo:
    gr.Markdown("""
        <div align="center">
          <h1 style="font-size: 42px; color: #2c3e50;">
                    Legal Query Analyser
          </h1>
        </div>
        """)
    password = gr.Textbox(label = 'Password',type='password')
    auth_message = gr.Textbox(label="Status", interactive=False)
    query_box = gr.Textbox(label = 'Enter your Legal Query',visible=False)
    submit = gr.Button('Submit Query',visible=False)
    clear = gr.Button('New Query',visible=False)
    answer_box = gr.Textbox(label = 'Answer',visible=False,interactive=False)
    state = gr.State([])

    password.submit(verify_answer,
                    inputs=password,
                    outputs=[query_box,submit,clear,answer_box,auth_message])

    submit.click(model_run,
                inputs=query_box,
                outputs=answer_box)
    
    clear.click(
        clear_all,
        inputs=None,
        outputs=[query_box,answer_box]
    )
demo.launch(share=True)