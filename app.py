from fastapi import FastAPI, Request, Form
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from rag_pipeline import process_video, ask_question

app = FastAPI()
templates = Jinja2Templates(directory="templates")

@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    return templates.TemplateResponse("index.html", {"request": request, "transcript_ready": False})

@app.post("/submit_video", response_class=HTMLResponse)
async def submit_video(request: Request, url: str = Form(...)):
    try:
        process_video(url)
        return templates.TemplateResponse("index.html", {"request": request, "transcript_ready": True})
    except Exception as e:
        return templates.TemplateResponse("index.html", {"request": request, "transcript_ready": False, "error": str(e)})

@app.post("/ask_question", response_class=HTMLResponse)
async def ask_question_route(request: Request, question: str = Form(...)):
    answer = ask_question(question)
    return templates.TemplateResponse("index.html", {"request": request, "transcript_ready": True, "answer": answer})
