from langchain.agents import create_agent
from langchain.agents.middleware import dynamic_prompt, ModelRequest

from chat_model import model
from vector_store import vector_store
from indexing_service import load_documents, create_chunks, store_embeddings

docs = load_documents()
all_chunks = create_chunks(docs)
store_embeddings(all_chunks)

@dynamic_prompt
def prommpt_with_context(request: ModelRequest) -> str:
    """"Inject context into state messages."""
    last_query = request.state["messages"][-1].content
    retrieved_docs = vector_store.similarity_search(last_query)

    docs_content = "\n\n".join([doc.page_content for doc in retrieved_docs])

    system_message = (
        "You are an AI assistant that helps people find information. "
        "Use the following context to answer the question.\n\n"
        f"Context:\n{docs_content}\n\n"
        "If the context does not contain the answer, "
        "respond with 'I don't know.'"
    )

    return system_message

agent = create_agent(model, tools=[], middleware=[prommpt_with_context])

query = "What is task decomposition in AI agents?"
for step in agent.stream({"messages": [{"role": "user", "content": query}]}, stream_mode="values"):
    step["messages"][-1].pretty_print()