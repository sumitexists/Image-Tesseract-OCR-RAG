
import pytesseract
from PIL import Image, UnidentifiedImageError
import io
import chromadb
from ollama import AsyncClient, ResponseError
import uuid
import logging

logger = logging.getLogger(__name__)
client = AsyncClient()
chroma_client = chromadb.PersistentClient(path="./chroma_data")
collection = chroma_client.get_or_create_collection(name="rag_documents")


async def extrat_embed_and_save(file: bytes, source_metadata: dict):
    # Step 1: OCR extraction
    try:
        image_stream = io.BytesIO(file)
        image_stream.seek(0)
        image = Image.open(image_stream)
        content = pytesseract.image_to_string(image)
    except UnidentifiedImageError:
        logger.error(f"Cannot open image from file: {source_metadata.get('filename', 'unknown')}")
        return
    except pytesseract.TesseractError as e:
        logger.error(f"OCR failed for {source_metadata.get('filename', 'unknown')}: {e}")
        return
    except Exception as e:
        logger.error(f"Unexpected error during image processing: {e}")
        return

    if not content or not content.strip():
        logger.warning(f"No text extracted from {source_metadata.get('filename', 'unknown')}")
        return

    # Step 2: Generate embeddings
    try:
        response = await client.embed(
            model='nomic-embed-text',
            input=content,
        )
    except ResponseError as e:
        logger.error(f"Ollama embedding failed: {e}")
        return
    except ConnectionError:
        logger.error("Cannot connect to Ollama. Is it running?")
        return
    except Exception as e:
        logger.error(f"Unexpected error during embedding: {e}")
        return

    # Step 3: Store in ChromaDB
    try:
        doc_id = str(uuid.uuid4())
        collection.add(
            ids=[doc_id],
            embeddings=[response.embeddings[0]],
            documents=[content],
            metadatas=[source_metadata]
        )
        logger.info(f"Stored document {doc_id} from {source_metadata.get('filename', 'unknown')}")
    except Exception as e:
        logger.error(f"ChromaDB storage failed: {e}")


async def reteriving_chunks(query : str):
    # Step 1: Embed the query
    try:
        response = await client.embed(
            model='nomic-embed-text',
            input=query
        )
    except ResponseError as e:
        raise RuntimeError(f"Ollama embedding failed: {e}")
    except ConnectionError:
        raise RuntimeError("Cannot connect to Ollama. Is it running?")

    # Step 2: Retrieve from ChromaDB
    try:
        chunks = collection.query(
            query_embeddings=[response.embeddings[0]],
            n_results=3
        )
    except Exception as e:
        raise RuntimeError(f"ChromaDB query failed: {e}")

    if not chunks["documents"] or not chunks["documents"][0]:
        raise RuntimeError("No relevant documents found in the database")

    return chunks, query


async def query_response(chunks : dict, query : str):
    try:
        context = "\n\n".join(chunks["documents"][0])
        response = await client.chat(
            model="qwen2.5-coder:7b",
            messages=[
                {
                    "role": "system",
                    "content": "You are a helpful assistant. Answer the user's question using ONLY the provided context below. If the context does not contain the answer, state that you do not know."
                },
                {
                    "role": "user",
                    "content": f"Context:\n{context}\n\nQuestion: {query}"
                }
            ],
            options={
                "num_ctx": 8192
            }
        )
        return response
    except ResponseError as e:
        raise RuntimeError(f"Ollama generation failed: {e}")
    except ConnectionError:
        raise RuntimeError("Cannot connect to Ollama. Is it running?")
    except Exception as e:
        raise RuntimeError(f"Unexpected error during response generation: {e}")