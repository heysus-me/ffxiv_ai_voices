import os
import asyncio
import time
import websockets
import json
import multiprocessing
import functools
import concurrent.futures

import sounddevice as sd
import torch
from kokoro_onnx import Kokoro

from tools.npc_voices_db import NPCVoiceDB
import random
import logging

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)

# Configure CPU/thread environment before heavy imports
# Reserve one core for the OS and other tasks where possible
CPU_COUNT = multiprocessing.cpu_count() or 1
USABLE_THREADS = max(1, CPU_COUNT - 1)

# Set common BLAS/OpenMP environment variables so native libs use more threads
os.environ.setdefault("OMP_NUM_THREADS", str(USABLE_THREADS))
os.environ.setdefault("OPENBLAS_NUM_THREADS", str(USABLE_THREADS))
os.environ.setdefault("MKL_NUM_THREADS", str(USABLE_THREADS))
os.environ.setdefault("NUMEXPR_NUM_THREADS", str(USABLE_THREADS))

logger.info(f"CPU cores: {CPU_COUNT}, allowing {USABLE_THREADS} threads for native libs")

# Initialize the database
database_path = 'npc_voices.db'
db = NPCVoiceDB(database_path)

# Load model (you can switch to int8 for faster but lower-quality inference)
def create_kokoro(model_path, voices_path):
    """Try to initialize `Kokoro` using a GPU provider when available.

    This function probes `onnxruntime` for the `CUDAExecutionProvider` and
    then attempts several common constructor argument patterns some wrappers
    use (`device='cuda'`, `providers=[...]`, `execution_provider=...`). If
    none of those work it falls back to the original CPU-only constructor.
    """
    try:
        import onnxruntime as ort
        providers = ort.get_available_providers()
        logger.info(f"ONNXRuntime providers: {providers}")
        use_cuda = "CUDAExecutionProvider" in providers
    except Exception as e:
        logger.info(f"onnxruntime not available or failed to query providers: {e}")
        use_cuda = False

    # Prefer creating an explicit ONNX Runtime session and passing it to Kokoro.
    # This avoids relying on the wrapper's constructor kwargs and gives
    # us full control over the execution providers.
    try:
        import onnxruntime as rt
    except Exception as e:
        logger.info(f"onnxruntime import failed: {e}; falling back to CPU Kokoro")
        return Kokoro(model_path, voices_path)

    providers = ["CPUExecutionProvider"]
    try:
        available = rt.get_available_providers()
        logger.info(f"ONNXRuntime available providers: {available}")
        # Prefer CUDA if available
        if "CUDAExecutionProvider" in available:
            providers = ["CUDAExecutionProvider"]
        elif "CPUExecutionProvider" in available:
            providers = ["CPUExecutionProvider"]
    except Exception as e:
        logger.info(f"Failed to query providers: {e}")

    # Allow explicit override via env var (keeps parity with kokoro_onnx behavior)
    env_provider = os.getenv("ONNX_PROVIDER")
    if env_provider:
        providers = [env_provider]

    logger.info(f"Creating InferenceSession with providers={providers}")
    try:
        sess = rt.InferenceSession(model_path, providers=providers)
        # Use the classmethod to construct Kokoro from an existing session
        return Kokoro.from_session(sess, voices_path)
    except Exception as e:
        logger.warning(f"Failed to create InferenceSession with providers {providers}: {e}")
        logger.info("Falling back to default Kokoro constructor (CPU)")
        return Kokoro(model_path, voices_path)


kokoro = create_kokoro("kokoro-v1.0.fp16.onnx", "voices-v1.0.bin")
#kokoro = Kokoro("kokoro-v1.0.int8.onnx", "voices-v1.0.bin")

male_voices = []
female_voices = []
generic_voices = ['af_alloy']

for voice_id in kokoro.voices.keys():
    if voice_id.startswith(("am_", "bm_", "cm_", "jm_")):
        male_voices.append(voice_id)
    elif voice_id.startswith(("af_", "bf_", "cf_", "jf_")):
        female_voices.append(voice_id)

# Function to handle the chat client

def determine_voice_gender(response):
    # time how long this takes
    start_time = time.time()
    
    logger.info(f"Determining voice gender for response: {response}")
    # Assign a random voice if NPC does not have one
    if response["Voice"]["Name"] == "Male":
        voice = random.choice(male_voices)
    elif response["Voice"]["Name"] == "Female":
        voice = random.choice(female_voices)
    else:
        voice = random.choice(generic_voices)

    end_time = time.time()
    logger.info(f"Assigned voice: {voice}")
    logger.info(f"Time taken to determine voice gender: {end_time - start_time} seconds")
    return voice

async def chat():
    async with websockets.connect('ws://127.0.0.1:1010/Messages') as websocket:
        while True:
            # Receive a message from the server
            response = await websocket.recv()
            
            data = json.loads(response)
            logger.info(f"Received: {data}")
            if "Cancel" in data["Type"]:
                logger.info("Received cancel message, skipping playback.")
            else:
                voice = db.get_npc_voice(data["NpcId"])
                logger.info(f"Retrieved voice from DB for NPC {data['NpcId']}: {voice}")
                cached = bool(voice)
                if cached:
                    logger.info(f"Using cached voice for NPC {data['NpcId']}: {voice}")
                else:
                    logger.info(f"No cached voice found for NPC {data['NpcId']}, determining voice gender.")
                    voice = determine_voice_gender(data)
                    db.add_npc_voice(data["NpcId"], voice)

                # Generate speech once, whether voice was cached or newly assigned
                start_time = time.time()
                samples, sample_rate = kokoro.create(
                    data["Payload"],
                    voice=voice,
                    speed=1.0,
                    lang="en-us"
                )
                end_time = time.time()
                source = "cached" if cached else "determined"
                logger.info(f"{source.capitalize()} Time taken to generate speech: {end_time - start_time} seconds")
                sd.play(samples, sample_rate)
                #sd.wait()  # Wait until playback is finished
                logger.info("Playback finished")

# Run the client
if __name__ == "__main__":
    asyncio.run(chat())
