# Ejemplo conceptual con LlamaIndex
from llama_index.core.node_parser import SentenceSplitter

splitter = SentenceSplitter(
    chunk_size=2048,        # caracteres por chunk
    chunk_overlap=200       # solapamiento entre chunks
)
nodes = splitter.get_nodes_from_documents(documents)