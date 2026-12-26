import json
import chromadb
import numpy as np

from src.parser import PROCESSED_DIR
from src.embedder import load_chunks, embed_texts


CHROMA_DIR = PROCESSED_DIR / "chroma"

COLLECTION_NAME = "castle_structure"

client = chromadb.PersistentClient(
    path=str(CHROMA_DIR)
)


def prepare_metadata(chunk):

    metadata = chunk["metadata"]

    result = {
        "source": chunk["source"],
        "source_ids": json.dumps(chunk["source_ids"]),
        "token_count": chunk["token_count"]
    }

    for key, value in metadata.items():

        if isinstance(value, (str, int, float, bool)):
            result[key] = value

        else:
            result[key] = json.dumps(
                value,
                ensure_ascii=False
            )

    return result


def build_vector_store():

    chunks = load_chunks("structure")

    embeddings = np.load(
        PROCESSED_DIR / "structure_embeddings.npy"
    )

    if len(chunks) != len(embeddings):
        raise ValueError(
            "Chunk and embedding counts do not match"
        )

    existing_collections = [
        collection.name
        for collection in client.list_collections()
    ]

    if COLLECTION_NAME in existing_collections:
        client.delete_collection(COLLECTION_NAME)

    collection = client.create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"}
    )

    collection.add(
        ids=[
            chunk["chunk_id"]
            for chunk in chunks
        ],
        documents=[
            chunk["text"]
            for chunk in chunks
        ],
        embeddings=embeddings.tolist(),
        metadatas=[
            prepare_metadata(chunk)
            for chunk in chunks
        ]
    )

    print("Vector store created successfully")
    print("Collection:", COLLECTION_NAME)
    print("Stored chunks:", collection.count())

    return collection


def get_collection():

    return client.get_collection(
        name=COLLECTION_NAME
    )


def semantic_search(
    question: str,
    top_k: int = 10,
    where: dict | None = None
):

    collection = get_collection()

    query_embedding = embed_texts([question])[0]

    results = collection.query(
        query_embeddings=[
            query_embedding.tolist()
        ],
        n_results=min(top_k, collection.count()),
        where=where,
        include=[
            "documents",
            "metadatas",
            "distances"
        ]
    )

    chunks = []

    for index, chunk_id in enumerate(
        results["ids"][0]
    ):

        metadata = results["metadatas"][0][index]

        chunks.append({
            "chunk_id": chunk_id,
            "text": results["documents"][0][index],
            "source": metadata["source"],
            "source_ids": json.loads(
                metadata["source_ids"]
            ),
            "metadata": metadata,
            "token_count": metadata["token_count"],
            "score": 1 - results["distances"][0][index]
        })

    return chunks


if __name__ == "__main__":

    build_vector_store()

    question = input("\nEnter your question: ")

    chunks = semantic_search(
        question,
        top_k=5
    )

    for rank, chunk in enumerate(chunks, start=1):

        print(f"\nRank: {rank}")
        print("Chunk ID:", chunk["chunk_id"])
        print("Score:", chunk["score"])
        print("Text:", chunk["text"])