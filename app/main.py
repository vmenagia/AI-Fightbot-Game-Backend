from pathlib import Path
import json
from fastapi import FastAPI, BackgroundTasks, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel

from ml.fine_tune import fine_tune

BASE_DIR = Path(__file__).resolve().parent.parent  # getting the root directory
DATA_DIR = BASE_DIR / "storage" / "data" # data
INITIAL_BRAIN_PATH = BASE_DIR / "checkpoints" / "bot_brain_advanced.onnx" # initial brain
BOTS_DIR = BASE_DIR / "storage" / "bots" # the bots 

DATA_DIR.mkdir(parents=True, exist_ok=True)
BOTS_DIR.mkdir(parents=True, exist_ok=True) # these create the folders if they dont exist

app = FastAPI(title="Game Server") # create server

bot_states : dict[str, dict] = {} # this stored status, version and error for every bot

# class that will contain the bot id and the json training data as frames
class SessionUploadRequest(BaseModel):
    bot_id: str
    frames: list[dict]

# the function that runs the fine tuning
def _run_fine_tune(data_path: Path, bot_path: Path, bot_id: int):
    current_version = bot_states.get(bot_id, {}).get("version", 0) # gets the current version if it exists or fills in 0
    # tries to call fine_tune from the ml.fine_tune module and wraps errors in an exception
    # updates the bot info accordingly
    try:

        fine_tune(INITIAL_BRAIN_PATH, bot_path, data_path)

        bot_states[bot_id] = {
            "status": "ready",
            "version": current_version + 1,
            "error": None
        }
    except Exception as e:
        bot_states[bot_id] = {
            "status": "failed",
            "version": current_version,
            "error": str(e)      
    }

# uploads the json training data and starts training 
@app.post("/api/sessions/upload")
def upload_data(req: SessionUploadRequest, background_tasks: BackgroundTasks):
    # throws an error if the data is empty
    if not req.frames:
        raise HTTPException(status_code=400, detail="Can't upload empty training data.")

    data_file = DATA_DIR / f"{req.bot_id}_latest_data.json" # path to save the data
    data_file.write_text(json.dumps(req.frames), encoding="utf-8") # saves the data

    current_version = bot_states.get(req.bot_id, {}).get("version", 0) # gets the current version if it exists or fills in 0

    save_bot = BOTS_DIR / f"{req.bot_id}_{current_version}_brain.onnx" # path to eventually save the bot

    # updates the state
    bot_states[req.bot_id] = {
        "status": "training",
        "version": current_version,
        "error": None
    }

    background_tasks.add_task(_run_fine_tune, data_file, save_bot, req.bot_id) # adds training task to the background

    return {"status": "training", "bot_id": req.bot_id} # returns response to the client before training ends

# this sends back the bots status version and if there is an error 
@app.get("/api/bots/{bot_id}/status")
def get_bot_status(bot_id: str):
    # if the bot does not exist an error is raised
    if bot_id not in bot_states:
        raise HTTPException(status_code=404, detail="Bot not found")
    return bot_states[bot_id] # returns the info

#dowloads the onnx model
@app.get("/api/bots/{bot_id}/model.onnx")
def download_bot_brain(bot_id: str):
    brain_path = BOTS_DIR / f"{bot_id}_brain.onnx" # path where the .onnx model is stored
    current_version = bot_states.get(bot_id, {}).get("version", 0) # gets the current version if it exists or fills in 0
    # if the model does not exist throw an error
    if not brain_path.exists():
        raise HTTPException(status_code=404, detail="Model not found")
    # return the file
    return FileResponse(
        path=str(brain_path),
        media_type = "application/octet-stream",
        filename = f"{bot_id}_{current_version}_brain.onnx"
    )
