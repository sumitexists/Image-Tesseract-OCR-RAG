from typing import Annotated
from fastapi import FastAPI, UploadFile, File, Body, BackgroundTasks, HTTPException
from backend.backgroundtasks import extrat_embed_and_save, query_response, reteriving_chunks

app = FastAPI()


@app.post("/", status_code=201)
async def create_upload_file(file: Annotated[UploadFile, File(media_type="image/png")], backgroundtask: BackgroundTasks) -> dict:
    # Validate file type
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Only image files are supported")

    # Read file
    file_binary = await file.read()
    if not file_binary:
        raise HTTPException(status_code=400, detail="Uploaded file is empty")

    backgroundtask.add_task(extrat_embed_and_save, file_binary, {"filename": file.filename, "Content-type": file.content_type})
    return {
        "status": "success",
        "message": "Text received. Processing with Ollama in the background."
    }


@app.post("/query")
async def response_query(query: Annotated[str, Body(embed=True)]) -> dict:
    if not query or not query.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty")

    try:
        chunks, query = await reteriving_chunks(query)
        response = await query_response(chunks, query)
    except RuntimeError as e:
        raise HTTPException(status_code=500, detail=str(e))

    return {
        "Response": response["message"]["content"]
    }
