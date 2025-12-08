
import torch
import numpy as np
import sounddevice as sd
import soundfile as sf
import onnxruntime as ort
import os

from kokoro_onnx import Kokoro

import asyncio
import time
import websockets
import json


import torch
import sounddevice as sd
import onnxruntime as ort
from kokoro_onnx import Kokoro

from tools.npc_voices_db import NPCVoiceDB
import random
import logging
import argparse

args = argparse.ArgumentParser(description="FFXIV AI Voices Client")
args.add_argument('--websocket-url', type=str, default='ws://127.0.0.1:1010/Messages', help='WebSocket server URL')
args.add_argument('--speed', type=float, default=1.0, help='Speech speed multiplier')
args.add_argument('--cache-audio', action='store_true', help='Cache generated audio files')
args.add_argument('--db-path', type=str, default='npc_voices.db', help='Path to the NPC voices database')
args.add_argument('--debug', action='store_true', help='Enable debug logging')
args = args.parse_args()

# Set up logging
logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.DEBUG if args.debug else logging.INFO)
logger.info("Starting FFXIV AI Voices Client")
logger.info( f"Using torch version: {torch.__version__}" )
logger.info( f"Using onnxruntime version: {ort.__version__}" )
logger.info( f"Using device: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}" )
logger.info( f"Using ONNX Runtime device: {ort.get_device()}" )

# Initialize the database
database_path = args.db_path
db = NPCVoiceDB(database_path)

#kokoro = create_kokoro("kokoro-v1.0.fp16.onnx", "voices-v1.0.bin")
kokoro = Kokoro("kokoro-v1.0.onnx", "voices-v1.0.bin")
#kokoro = Kokoro("kokoro-v1.0.int8.onnx", "voices-v1.0.bin")

male_voices = []
female_voices = []
generic_voices = ['af_alloy']

for voice_id in kokoro.voices.keys():
    if voice_id.startswith(("am_", "bm_")):
        male_voices.append(voice_id)
    elif voice_id.startswith(("af_", "bf_")):
        female_voices.append(voice_id)

def write_to_mp3(npcid, hash_data, samples, sr):
    # If audio_cache directory does not exist, create it
    os.makedirs("audio_cache", exist_ok=True)
    # If npcid_audio_cache directory does not exist, create it
    os.makedirs(f"audio_cache/{npcid}", exist_ok=True)
    filename = f"audio_cache/{npcid}/{hash_data}.mp3"
    sf.write(filename, samples, sr)
    logger.info(f"Saved audio to {filename}")

def is_audio_cached(npcid, hash_data):
    filename = f"audio_cache/{npcid}/{hash_data}.mp3"
    return os.path.isfile(filename)

def play_audio_from_cache(npcid, hash_data):
    filename = f"audio_cache/{npcid}/{hash_data}.mp3"
    samples, sr = sf.read(filename, dtype='float32')
    sd.play(samples, sr)
    logger.info(f"Playing audio from cache: {filename}")
    sd.wait()  # Wait until playback is finished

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
    try:
        async with websockets.connect(args.websocket_url) as websocket:
            while True:
                # Receive a message from the server
                response = await websocket.recv()
                
                data = json.loads(response)
                logger.info(f"Received: {data}")
                hash_data = hash(data["Payload"])
                logger.info(f"Received message with hash: {hash_data}")
                if "Cancel" in data["Type"]:
                    logger.info("Received cancel message, skipping playback.")
                    continue
                else:
                    if is_audio_cached(data["NpcId"], hash_data):
                        logger.info(f"Audio is cached for NPC {data['NpcId']} with hash {hash_data}, playing from cache.")
                        play_audio_from_cache(data["NpcId"], hash_data)
                        continue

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
                    samples, sr = kokoro.create(
                        data["Payload"], speed=args.speed, voice=voice)
                    samples = np.asarray(samples, dtype=np.float32)
                    end_time = time.time()
                    source = "cached" if cached else "determined"
                    logger.info(f"{source.capitalize()} Time taken to generate speech: {end_time - start_time} seconds")
                    sd.play(samples, sr)
                    logger.info("Playback finished")
                    if args.cache_audio:
                        start_time = time.time()
                        write_to_mp3(data["NpcId"], hash_data, samples, sr)
                        end_time = time.time()
                        logger.info(f"Time taken to write audio to MP3: {end_time - start_time} seconds")

    except ConnectionRefusedError as e:
        logger.error(f"Connection error: {e}")
        print("Could not connect to the server. Please ensure the server is running.")

# Run the client
if __name__ == "__main__":
    # Exit on enter key press or Ctrl+c
    try:
        try:
            asyncio.run(chat())
        except websockets.exceptions.ConnectionClosedError as e:
            print(f"Connection closed by server: {e}")
    except KeyboardInterrupt:
        print("Exiting...")