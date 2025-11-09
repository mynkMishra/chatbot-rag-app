import bs4
from langchain_community.document_loaders import WebBaseLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents.base import Document

from vector_store import vector_store
from config import USER_AGENT

def load_documents():
    ''' 1. Indexing '''
    ''' 1.1 Loading Documents using Document Loader '''

    bs4_strainer = bs4.SoupStrainer(class_=("post-title", "post-header", "post-content"))
    loader = WebBaseLoader(
        web_paths=("https://lilianweng.github.io/posts/2023-06-23-agent/",),
        bs_kwargs = {"parse_only": bs4_strainer},
        header_template={"User-Agent": USER_AGENT},
    )

    docs = loader.load()

    assert len(docs) == 1
    print(f"Total characters: {len(docs[0].page_content)}")

    return docs

def create_chunks(docs):
    ''' 1.2 Splitting Documents into Chunks '''
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        add_start_index=True,
    )

    all_splits = text_splitter.split_documents(docs)

    print(f"Total chunks: {len(all_splits)}")
    # print(f"Chunk preview: {all_splits[0].page_content}...")

    ''' 1.3 Creating Vector Store from Chunks '''
    all_chunks = []
    for split in all_splits:
        document = Document(page_content=split.page_content, metadata=split.metadata) 
        all_chunks.append(document)

    return all_chunks

def store_embeddings(all_chunks):
    document_ids = vector_store.add_documents(all_chunks)

    print(f"Document IDs: {document_ids}")