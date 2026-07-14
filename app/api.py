from __future__ import annotations

from pathlib import Path
from tempfile import NamedTemporaryFile
from uuid import uuid4
import shutil

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel

from .analyzer import SquatAnalyzer
from .video import BROWSER_MIME, BROWSER_SUFFIX


OUTPUT_DIR = Path("outputs")
OUTPUT_DIR.mkdir(exist_ok=True)

app = FastAPI(
    title="Motion MSK Analysis API",
    version="0.1.0",
    description="Prototype pose-based movement analysis. Not for diagnosis.",
)
analyzer = SquatAnalyzer()
results: dict[str, dict] = {}


class AnalysisResponse(BaseModel):
    analysis_id: str
    summary: dict
    frame_count: int
    annotated_video_url: str


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/analyze/squat", response_model=AnalysisResponse)
async def analyze_squat(
    file: UploadFile = File(...),
    view: str = Form("front"),
) -> AnalysisResponse:
    if view not in {"front", "side"}:
        raise HTTPException(status_code=400, detail="view must be 'front' or 'side'")

    suffix = Path(file.filename or "video.mp4").suffix.lower()
    if suffix not in {".mp4", ".mov", ".avi", ".mkv", ".webm"}:
        raise HTTPException(status_code=400, detail="Unsupported video extension.")

    analysis_id = uuid4().hex
    output_path = OUTPUT_DIR / f"{analysis_id}{BROWSER_SUFFIX}"

    try:
        with NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            shutil.copyfileobj(file.file, tmp)
            temp_path = Path(tmp.name)

        result = analyzer.analyze(temp_path, output_path, view=view)
        results[analysis_id] = result
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    finally:
        if "temp_path" in locals():
            temp_path.unlink(missing_ok=True)

    return AnalysisResponse(
        analysis_id=analysis_id,
        summary=result["summary"],
        frame_count=len(result["frames"]),
        annotated_video_url=f"/analysis/{analysis_id}/video",
    )


@app.get("/analysis/{analysis_id}")
def get_analysis(analysis_id: str) -> dict:
    if analysis_id not in results:
        raise HTTPException(status_code=404, detail="Analysis not found.")
    result = results[analysis_id]
    return {"summary": result["summary"], "frames": result["frames"]}


@app.get("/analysis/{analysis_id}/video")
def get_video(analysis_id: str) -> FileResponse:
    result = results.get(analysis_id)
    if not result:
        raise HTTPException(status_code=404, detail="Analysis not found.")
    return FileResponse(
        result["annotated_video_path"],
        media_type=BROWSER_MIME,
        filename=f"{analysis_id}-annotated{BROWSER_SUFFIX}",
    )
