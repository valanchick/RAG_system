import os
import torch
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings, HuggingFacePipeline
from langchain_community.vectorstores import FAISS
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline, BitsAndBytesConfig
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, RunnablePassthrough

import config

class RAGPipeline:
    def __init__(self):
        self.embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-mpnet-base-v2")
        self.vector_store = self._load_or_create_vector_store()
        self.llm = self._load_llm()
        self.chain = self._build_chain()

    def _load_or_create_vector_store(self):
        if os.path.exists(config.DB_PATH):
            print(f"[RAG] Loading vector store from {config.DB_PATH}...")
            return FAISS.load_local(config.DB_PATH, self.embeddings, allow_dangerous_deserialization=True)
        
        print("[RAG] Creating new vector store...")
        if not os.path.exists(config.DATA_PATH):
            os.makedirs(config.DATA_PATH)
            with open(f"{config.DATA_PATH}/readme.txt", "w") as f:
                f.write("Это пример текста для RAG системы.")

        loader = DirectoryLoader(config.DATA_PATH, glob="**/*.txt", loader_cls=TextLoader)
        docs = loader.load()
        
        splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
        split_docs = splitter.split_documents(docs)

        vector_store = FAISS.from_documents(split_docs, self.embeddings)
        vector_store.save_local(config.DB_PATH)
        return vector_store

    def _load_llm(self):
        bnb_config = BitsAndBytesConfig(
            load_in_4bit = True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16
        )
        tokenizer = AutoTokenizer.from_pretrained(config.MODEL_ID)
        model = AutoModelForCausalLM.from_pretrained(config.MODEL_ID, quantization_config=bnb_config, device_map="auto")

        pipe = pipeline(
            "text_generation",
            model=model,
            tokenizer=tokenizer,
            return_full_text=False,
            **config.GEN_PARAMS
        )
        return HuggingFacePipeline(pipeline=pipe)

    def _build_chain(self):
        retriever = self.vector_store.as_retriever(search_kwargs={"k": 3})
        
        template = """Answer the question based ONLY on the context:
        Context: {context}
        Question: {question}
        Answer:"""
        
        prompt = ChatPromptTemplate.from_template(template)
        
        def format_docs(docs):
            return "\n\n".join([d.page_content for d in docs])

        return (
            {"context": retriever | format_docs, "question": RunnablePassthrough()}
            | prompt
            | self.llm
            | StrOutputParser()
        )

    def get_answer(self, question: str) -> str:
        return self.chain.invoke(question)