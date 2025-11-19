from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel
import torch
import numpy as np
import sounddevice as sd
import whisper
from scipy.io.wavfile import write
import tempfile, os, traceback, sys
from fastapi.middleware.cors import CORSMiddleware
import sqlite3
import json
from datetime import datetime
import cv2
import base64
import asyncio

app = FastAPI(title="Voice Command Planner")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Camera lock to prevent concurrent access
camera_lock = asyncio.Lock()

# --- Import T5 Multi-Task utilities ---
from t5_multitask import MultiTaskT5, predict_multitask, parse_linearized_plan, tokenizer, DEVICE

# --- Import Object Detection ---
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from object_distance_detection.o_d_d import objectDetectionProcessor

# --- Import Normalization utilities ---
from normalization_module.normalization import load_normalization_model, normalize_command

# --- Import Token Assembler ---
from token_assembler import TokenAssembler

# --- Import Speed and Duration utilities ---
from speed_duration_mapping.speed_mapper import SpeedMapper
from speed_duration_mapping.duration_mapper import DurationCalculator

# ----------- Settings -------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "models", "final_multitask_model.pt")
TOKENIZER_PATH = os.path.join(BASE_DIR, "multitask_tokenizer")
FS = 16000
SECONDS = 5
DB_PATH = os.path.join(BASE_DIR, "commands.db")

# ----------- Request Models -------------
class TextCommandRequest(BaseModel):
    command: str

class ObjectDetectionRequest(BaseModel):
    target_object: str

# ----------- Load Models & DB at Startup -------------
@app.on_event("startup")
async def load_resources():
    global nlp_model, asr_model, db_conn, od_processor, norm_tokenizer, norm_model
    try:
        # Load NLP model (T5 Multi-Task)
        nlp_model = MultiTaskT5("t5-small", num_intent_classes=4, num_slot_types=6)
        nlp_model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
        nlp_model.to(DEVICE).eval()

        # Load ASR model
        asr_model = whisper.load_model("base")
        
        # Load Normalization model
        norm_tokenizer, norm_model = load_normalization_model()
        print("✅ Normalization model loaded")
        
        # Initialize Object Detection Processor (no persistent camera)
        od_processor = objectDetectionProcessor(camera_id=0, debug=False)
        
        print("✅ All models loaded")

        # Set up SQLite DB with updated schema
        db_conn = sqlite3.connect(DB_PATH, check_same_thread=False)
        cursor = db_conn.cursor()
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS commands (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT,
                model_path TEXT,
                transcribed_command TEXT,
                parsed_plan_json TEXT,
                normalized_plan_json TEXT,
                assembled_tokens_json TEXT,
                input_type TEXT
            )
        ''')
        
        # Create standalone object detection results table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS object_detections (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT,
                target_object TEXT,
                detection_result_json TEXT
            )
        ''')
        
        db_conn.commit()
        print("✅ Database initialized")
    except Exception as e:
        print(f"❌ Startup error: {e}")
        raise

@app.on_event("shutdown")
async def shutdown_resources():
    """Cleanup resources on shutdown"""
    global od_processor, db_conn
    if od_processor:
        od_processor.close()
    if db_conn:
        db_conn.close()
    print("✅ Shutdown complete")

# ----------- Helpers -------------

def record_and_transcribe():
    """Record audio and transcribe using Whisper"""
    try:
        print("🎤 Recording…")
        recording = sd.rec(int(SECONDS * FS), samplerate=FS,
                           channels=1, dtype='float32')
        sd.wait()

        audio_data = np.squeeze(recording)
        if audio_data.max() > 0:
            audio_data = audio_data / np.max(np.abs(audio_data))

        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            write(tmp.name, FS, (audio_data * 32767).astype(np.int16))
            result = asr_model.transcribe(tmp.name, language="en")
        os.unlink(tmp.name)
        return result.get("text", "").strip()
    except Exception:
        traceback.print_exc()
        return ""

def store_command(timestamp, model_path, transcribed_command, parsed_plan, normalized_plan, assembled_tokens, input_type="voice"):
    """Store command in SQLite database"""
    try:
        cursor = db_conn.cursor()
        cursor.execute('''
            INSERT INTO commands (timestamp, model_path, transcribed_command, parsed_plan_json, normalized_plan_json, assembled_tokens_json, input_type)
            VALUES (?, ?, ?, ?, ?, ?, ?)
        ''', (
            timestamp,
            model_path,
            transcribed_command,
            json.dumps(parsed_plan),
            json.dumps(normalized_plan),
            json.dumps(assembled_tokens),
            input_type
        ))
        db_conn.commit()
        print("💾 Command stored in DB")
    except Exception:
        traceback.print_exc()

def store_object_detection(timestamp, target_object, detection_result):
    """Store standalone object detection result in database"""
    try:
        cursor = db_conn.cursor()
        cursor.execute('''
            INSERT INTO object_detections (timestamp, target_object, detection_result_json)
            VALUES (?, ?, ?)
        ''', (
            timestamp,
            target_object,
            json.dumps(detection_result)
        ))
        db_conn.commit()
        print(f"💾 Object detection stored in DB: {target_object}")
    except Exception:
        traceback.print_exc()

async def process_command(command_text, input_type="voice"):
    """Process a command (from voice or text) and return results"""
    try:
        # STEP 1: Generate plan using T5 multitask model
        print("🔍 STEP 1: Generating plan from T5 model...")
        results = predict_multitask(nlp_model, [command_text])
        plan_str = results[0]['plan']
        plan_json = parse_linearized_plan(plan_str)

        # Extract actions list from plan_json
        actions = plan_json.get('plan', []) if isinstance(plan_json.get('plan'), list) else []
        if not actions:
            actions = []
            
        print(f"📋 Parsed {len(actions)} actions from plan")

        # STEP 2: Object Detection (if needed)
        print("🔍 STEP 2: Checking if object detection is needed...")
        needs_detection = any(
            action.get('destination') not in [None, '<none>', 'none', ''] 
            for action in actions
        )
        
        if needs_detection:
            print("🔍 Object detection needed, activating camera...")
            async with camera_lock:
                # Find the action that needs detection
                for action in actions:
                    dest = action.get('destination', '')
                    if dest and dest not in ['<none>', 'none', '']:
                        detection_result = od_processor.detect_calculate(dest)
                        
                        if detection_result['found']:
                            # Update the action with detected values
                            action['distance'] = detection_result['distance']
                            action['direction'] = detection_result['direction']
                            
                            plan_json['detection_status'] = "Success"
                            plan_json['detection_confidence'] = detection_result['confidence']
                            plan_json['too_close'] = detection_result.get('too_close', False)
                            
                            print(f"✅ Object detected at {detection_result['distance']}m, direction: {detection_result['direction']}")
                        else:
                            plan_json['detection_status'] = "Failed"
                            plan_json['error'] = detection_result.get('error', 'Object not found')
                            print(f"❌ Object not detected: {dest}")
                        break
                    
            print("✅ Object detection complete")
        else:
            print("⏭️ No object detection needed")

        # STEP 3: Token Assembly using TokenAssembler
        print("🔧 STEP 3: Assembling tokens using TokenAssembler...")
        try:
            assembler = TokenAssembler(plan_list=actions)
            assembled_tokens_list = assembler.assemble()
            
            # Build normalized plan from assembled tokens
            normalized_plan = {
                "plan": [token.get('normalized_command', f"{token['action']}-{token['direction']}-{token['degree']}") 
                        for token in assembled_tokens_list]
            }
            
            assembled_tokens = {"tokens": assembled_tokens_list}
            print(f"✅ Assembled {len(assembled_tokens_list)} tokens successfully")
            
        except Exception as e:
            print(f"⚠️ Token assembly error: {e}")
            traceback.print_exc()
            assembled_tokens = {"tokens": []}
            normalized_plan = {"plan": []}

        timestamp = datetime.utcnow().isoformat()

        # Store in DB automatically
        store_command(timestamp, MODEL_PATH, command_text, plan_json, normalized_plan, assembled_tokens, input_type)

        return {
            "timestamp": timestamp,
            "transcription": command_text,
            "linearized_plan": plan_str,
            "parsed_plan": plan_json,
            "normalized_plan": normalized_plan,
            "assembled_tokens": assembled_tokens,
            "input_type": input_type
        }
    except Exception as e:
        raise e
    
def generate_camera_frames():
    """Generator function to stream camera frames"""
    camera = cv2.VideoCapture(0)
    try:
        while True:
            success, frame = camera.read()
            if not success:
                break
            
            ret, buffer = cv2.imencode('.jpg', frame)
            frame_bytes = buffer.tobytes()
            
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
    finally:
        camera.release()

# ----------- Endpoints -------------

@app.post("/record-once")
async def record_once():
    """
    Records 5 seconds of audio, transcribes it,
    generates a plan, normalizes it, assembles tokens, stores it in DB, and returns result.
    """
    try:
        command = record_and_transcribe()
        if not command:
            raise HTTPException(status_code=400, detail="No speech detected")

        result = await process_command(command, input_type="voice")
        return result
    except HTTPException:
        raise
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/text-command")
async def text_command(request: TextCommandRequest):
    """
    Accepts a text command, generates a plan, normalizes it, assembles tokens, stores it in DB, and returns result.
    """
    try:
        if not request.command or not request.command.strip():
            raise HTTPException(status_code=400, detail="Empty command provided")

        result = await process_command(request.command.strip(), input_type="text")
        return result
    except HTTPException:
        raise
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/commands")
async def get_all_commands():
    """
    Returns all stored commands from the database.
    """
    try:
        cursor = db_conn.cursor()
        cursor.execute("SELECT timestamp, model_path, transcribed_command, parsed_plan_json, normalized_plan_json, assembled_tokens_json, input_type FROM commands ORDER BY id DESC")
        rows = cursor.fetchall()

        commands = []
        for row in rows:
            timestamp, model_path, command, parsed_json, normalized_json, assembled_json, input_type = row
            commands.append({
                "timestamp": timestamp,
                "model_path": model_path,
                "transcribed_command": command,
                "parsed_plan": json.loads(parsed_json),
                "normalized_plan": json.loads(normalized_json) if normalized_json else None,
                "assembled_tokens": json.loads(assembled_json) if assembled_json else None,
                "input_type": input_type or "voice"
            })

        return {"commands": commands}
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/object-detections")
async def get_all_object_detections():
    """
    Returns all stored standalone object detection results from the database.
    """
    try:
        cursor = db_conn.cursor()
        cursor.execute("SELECT timestamp, target_object, detection_result_json FROM object_detections ORDER BY id DESC")
        rows = cursor.fetchall()

        detections = []
        for row in rows:
            timestamp, target_object, result_json = row
            detections.append({
                "timestamp": timestamp,
                "target_object": target_object,
                "detection_result": json.loads(result_json)
            })

        return {"detections": detections}
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/camera/stream")
async def camera_stream():
    """
    Stream camera feed as multipart MJPEG
    Blocks other camera operations while streaming
    """
    async with camera_lock:
        return StreamingResponse(
            generate_camera_frames(),
            media_type="multipart/x-mixed-replace; boundary=frame"
        )


@app.get("/camera/snapshot")
async def camera_snapshot():
    """
    Get a single snapshot from the camera
    """
    async with camera_lock:
        try:
            camera = cv2.VideoCapture(0)
            
            if not camera.isOpened():
                raise HTTPException(status_code=500, detail="Failed to open camera")
            
            success, frame = camera.read()
            camera.release()
            
            if not success:
                raise HTTPException(status_code=500, detail="Failed to capture frame")
            
            ret, buffer = cv2.imencode('.jpg', frame)
            img_base64 = base64.b64encode(buffer).decode('utf-8')
            
            return {
                "image": f"data:image/jpeg;base64,{img_base64}",
                "timestamp": datetime.utcnow().isoformat()
            }
        except HTTPException:
            raise
        except Exception as e:
            traceback.print_exc()
            raise HTTPException(status_code=500, detail=str(e))


@app.post("/detect-object")
async def detect_object(request: ObjectDetectionRequest):
    """
    Detect a specific object and return distance/direction.
    Stores the result in the database automatically.
    """
    async with camera_lock:
        try:
            result = od_processor.detect_calculate(request.target_object)
            
            timestamp = datetime.utcnow().isoformat()
            store_object_detection(timestamp, request.target_object, result)
            
            result['timestamp'] = timestamp
            
            # Add helpful message if too close
            if result.get('found') and result.get('too_close'):
                result['warning'] = f"Object is very close ({result['distance']}m). Direction indicates where it is: {result['direction']}"
            
            return result
        except Exception as e:
            traceback.print_exc()
            raise HTTPException(status_code=500, detail=str(e))


@app.get("/camera/status")
async def camera_status():
    """
    Check if camera is available
    """
    try:
        async with camera_lock:
            camera = cv2.VideoCapture(0)
            is_available = camera.isOpened()
            camera.release()
        
        return {
            "available": is_available,
            "camera_id": 0
        }
    except Exception as e:
        return {
            "available": False,
            "error": str(e)
        }