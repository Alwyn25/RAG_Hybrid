import io
from fastapi import UploadFile, HTTPException
from pypdf import PdfReader
from docx import Document

async def extract_text_from_pdf(file: UploadFile):
    try:
        file_content = await file.read()
        pdf_reader = PdfReader(io.BytesIO(file_content))
        text = ""
        for page in pdf_reader.pages:
            text += page.extract_text() or ""
        return text
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error processing PDF file: {e}")
    finally:
        await file.seek(0) # Reset file pointer for potential re-reads

async def extract_text_from_docx(file: UploadFile):
    try:
        file_content = await file.read()
        doc = Document(io.BytesIO(file_content))
        text = ""
        for para in doc.paragraphs:
            text += para.text + "\n"
        return text
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error processing DOCX file: {e}")
    finally:
        await file.seek(0) # Reset file pointer

async def process_document(file: UploadFile):
    filename = file.filename
    if filename.endswith(".pdf"):
        return await extract_text_from_pdf(file)
    elif filename.endswith(".docx"):
        return await extract_text_from_docx(file)
    else:
        raise HTTPException(status_code=400, detail="Unsupported file type. Please upload a PDF or DOCX file.")
