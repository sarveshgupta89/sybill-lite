import os
import time
from langchain_community.graphs import Neo4jGraph
from langchain_openai import OpenAIEmbeddings

def wait_for_neo4j():
    print("⏳ Waiting for Neo4j to be ready...")
    for _ in range(30):
        try:
            graph = Neo4jGraph(
                url=os.getenv("NEO4J_URI"),
                username=os.getenv("NEO4J_USERNAME"),
                password=os.getenv("NEO4J_PASSWORD")
            )
            graph.query("RETURN 1")
            print("✅ Neo4j is ready!")
            return graph
        except Exception:
            time.sleep(2)
    raise Exception("Neo4j failed to start in time.")

def seed_database():
    graph = wait_for_neo4j()
    embeddings = OpenAIEmbeddings()

    print("🌱 Seeding Database with CRM & Call Data...")

    # 1. Clear existing data
    graph.query("MATCH (n) DETACH DELETE n")

    # 2. Create Clear Graph Structure
    create_query = """
    MERGE (c:Company {name: 'Cyberdyne Systems'})
    MERGE (d:Deal {name: 'Project Skynet', value: 500000})
    MERGE (c)-[:HAS_DEAL]->(d)
    
    MERGE (p1:Person {name: 'Miles Dyson', role: 'Champion'})
    MERGE (p2:Person {name: 'Sarah Connor', role: 'Economic Buyer'})
    
    MERGE (d)-[:HAS_STAKEHOLDER]->(p1)
    MERGE (d)-[:HAS_STAKEHOLDER]->(p2)
    
    MERGE (b:Blocker {description: 'Security Compliance Review'})
    MERGE (d)-[:HAS_BLOCKER]->(b)
    
    CREATE (t1:TranscriptChunk {
        text: "Miles mentioned in the call that the budget is approved, but Sarah is worried about the security compliance timeline. She thinks it might push us to Q4."
    })
    CREATE (t2:TranscriptChunk {
        text: "We need to send the SOC2 report to their legal team by Friday. If we miss this, the deal slips."
    })
    
    MERGE (d)-[:DISCUSSED_IN]->(t1)
    MERGE (d)-[:DISCUSSED_IN]->(t2)
    """
    graph.query(create_query)

    # 3. Create Vector Index (Neo4j 5.x Syntax)
    print("🧠 Creating Vector Index...")
    try:
        # Check if index exists, if not create
        graph.query("""
        CREATE VECTOR INDEX transcript_vectors IF NOT EXISTS
        FOR (n:TranscriptChunk)
        ON (n.embedding)
        OPTIONS {indexConfig: {
          `vector.dimensions`: 1536,
          `vector.similarity_function`: 'cosine'
        }}
        """)
    except Exception as e:
        print(f"Index creation info: {e}")

    # 4. Generate & Store Embeddings
    print("Encoded Embeddings...")
    chunks = graph.query("MATCH (t:TranscriptChunk) RETURN elementId(t) as id, t.text as text")
    
    for chunk in chunks:
        vector = embeddings.embed_query(chunk['text'])
        # Valid Neo4j 5.x Cypher for setting list properties
        graph.query(
            "MATCH (t:TranscriptChunk) WHERE elementId(t) = $id SET t.embedding = $vector", 
            params={"id": chunk['id'], "vector": vector}
        )

    print("✅ Database Seeded Successfully!")

if __name__ == "__main__":
    seed_database()
