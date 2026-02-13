import os
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_community.graphs import Neo4jGraph
from langchain_community.vectorstores import Neo4jVector

app = FastAPI(title="Sybill-Lite GraphRAG API")

# 1. Initialize Connections
# We use a lazy init or retry logic in a real app, but docker depends_on helps here.
def get_graph():
    return Neo4jGraph(
        url=os.getenv("NEO4J_URI"),
        username=os.getenv("NEO4J_USERNAME"),
        password=os.getenv("NEO4J_PASSWORD")
    )

def get_vector_index():
    return Neo4jVector.from_existing_graph(
        embedding=OpenAIEmbeddings(),
        url=os.getenv("NEO4J_URI"),
        username=os.getenv("NEO4J_USERNAME"),
        password=os.getenv("NEO4J_PASSWORD"),
        index_name="transcript_vectors",
        node_label="TranscriptChunk",
        text_node_properties=["text"],
        embedding_node_property="embedding",
    )

class QueryRequest(BaseModel):
    question: str

@app.post("/ask_sybill")
async def ask_sybill(request: QueryRequest):
    try:
        llm = ChatOpenAI(model="gpt-4", temperature=0)
        graph = get_graph()
        vector_index = get_vector_index()
        
        user_query = request.question
        
        # --- CHANNEL 1: Semantic Search (Vector) ---
        vector_results = vector_index.similarity_search(user_query, k=3)
        semantic_context = "\n".join([doc.page_content for doc in vector_results])
        
        # --- CHANNEL 2: Graph Search (Structural) ---
        # A simple broad query to fetch deal context + blockers + stakeholders
        cypher_query = """
        MATCH (d:Deal)
        OPTIONAL MATCH (d)-[:HAS_BLOCKER]->(b:Blocker)
        OPTIONAL MATCH (d)-[:HAS_STAKEHOLDER]->(p:Person)
        RETURN 
            d.name as Deal, 
            collect(DISTINCT b.description) as Blockers, 
            collect(DISTINCT p.name + ' (' + p.role + ')') as Stakeholders
        LIMIT 5
        """
        graph_results = graph.query(cypher_query)
        
        # --- STEP 3: Synthesis ---
        system_prompt = f"""
        You are an expert Sales Intelligence AI. 
        
        CONTEXT FROM TRANSCRIPTS (What was said):
        {semantic_context}
        
        CONTEXT FROM KNOWLEDGE GRAPH (The relationships):
        {graph_results}
        
        USER QUESTION: {user_query}
        
        TASK: Combine the structural facts (who/what blocks) with the transcript details (why/nuance) to answer the user.
        """
        
        response = llm.invoke(system_prompt)
        return {"answer": response.content, "sources": [doc.page_content[:50] + "..." for doc in vector_results]}
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/")
def health_check():
    return {"status": "Sybill-Lite is running"}
