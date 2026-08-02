
import pytesseract
from PIL import Image, UnidentifiedImageError
import io
import chromadb
from ollama import AsyncClient, ResponseError
import uuid
import logging
import pymupdf

logger = logging.getLogger(__name__)
client = AsyncClient()
chroma_client = chromadb.PersistentClient(path="./chroma_data")
collection = chroma_client.get_or_create_collection(name="rag_documents")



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


async def extract_embed_save(file: bytes, source_metadata: dict):
    filename = source_metadata.get("filename", "unknown.pdf")
    file_extension = filename.split(".")[-1].lower() if '.' in filename else "pdf"
    try:
        with pymupdf.open(stream=file, filetype=file_extension) as doc:
            for page_num, page in enumerate(doc, start=1):
                pix = page.get_pixmap(dpi=150) 
                
                img_data = pix.tobytes("png")
                img = Image.open(io.BytesIO(img_data))
                combined_text = pytesseract.image_to_string(img)
                if combined_text.strip():
                    response = await client.embed(
                        model="nomic-embed-text",
                        input=combined_text
                    )
                    
                    page_id = f"{uuid.uuid4()}_page_{page_num}"
                    page_metadata = {**source_metadata, "page": page_num}
                    
                    collection.add(
                        ids=[page_id],
                        embeddings=[response.embeddings[0]],
                        documents=[combined_text],
                        metadatas=[page_metadata]
                    )
                    print("Database done")
                
    except UnidentifiedImageError:
        logger.error(f"Cannot open image from page data in file: {filename}")
        return
    except pytesseract.TesseractError as e:
        logger.error(f"OCR failed for {filename}: {e}")
        return
    except ResponseError as e:
        logger.error(f"Ollama embedding failed for {filename}: {e}")
        return
    except ConnectionError:
        logger.error("Cannot connect to Ollama. Is it running?")
        return
    except Exception as e:
        logger.error(f"Unexpected error processing {filename}: {e}.")
        return