from langchain_core.documents import Document
from langchain_ollama import ChatOllama
from langchain_experimental.graph_transformers import LLMGraphTransformer

llm = ChatOllama(model="llama3.1", temperature=0)
llm_transformer = LLMGraphTransformer(llm=llm)

docs = [Document(page_content="Giovanni Caruso, Amico's great-grandfather, was a man of the earth.")]
res = llm_transformer.convert_to_graph_documents(docs)
print("Result:")
for r in res:
    print(r)
