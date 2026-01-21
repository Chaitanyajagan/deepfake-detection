import os
import time
import uuid
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct

                                       
                                                                      
client = QdrantClient(path="qdrant_storage")

def get_collection_name(vector_size):
                                                               
    return f"deepfake_vectors_{vector_size}"

def store_embedding(vector, filename, prediction, probability):
\
\
\
\
\
\
\
\
       
    try:
                                 
        if hasattr(vector, 'tolist'):
            vector = vector.tolist()
            
        vector_size = len(vector)
        collection_name = get_collection_name(vector_size)

                                                      
        collections = client.get_collections().collections
        exists = any(c.name == collection_name for c in collections)
        
        if not exists:
            client.create_collection(
                collection_name=collection_name,
                vectors_config=VectorParams(size=vector_size, distance=Distance.COSINE),
            )
            print(f"Created collection: {collection_name}")

                        
        point_id = str(uuid.uuid4())
        point = PointStruct(
            id=point_id,
            vector=vector,
            payload={
                "filename": filename,
                "prediction": prediction,
                "probability": float(probability),
                "timestamp": time.time()
            }
        )

                          
        client.upsert(
            collection_name=collection_name,
            points=[point]
        )
        print(f"Stored embedding for {filename} in {collection_name}")
        return True

    except Exception as e:
        print(f"Error storing embedding in Qdrant: {e}")
        return False
