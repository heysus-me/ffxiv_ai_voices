import logging
import asyncio

# Used by client class
import json
import websockets
import time
import random
from tools.npc_voices_db import NPCVoiceDB

# Used by voices class
import os
import sounddevice as sd
from huggingface_hub import snapshot_download
from kokoro import KPipeline

logger = logging.getLogger(__name__)

class Client:
    def __init__(self, websocket_url:str="ws://127.0.0.1:1010/Messages", db_path:str="npc_voices.db", speed:float=1.35):
        self.websocket_url = websocket_url
        self.v = Voice()
        self.db_path = db_path
        self.speed = speed
        self.db = NPCVoiceDB(self.db_path)
    # Connect to websocket

    async def connect(self):
        async with websockets.connect(self.websocket_url) as websocket:
            while True:
                # Receive a message
                response = await websocket.recv()
                data = json.loads(response)
                logger.debug(f"Received: {data}")
                #data["Speaker"] = data.get("Speaker", "unknown_npc").replace(" ", "_").lower()
                data["Speaker"] = speaker if (speaker := data.get("Speaker", "")) else "unknown_npc"
                logger.debug(f"Processed Speaker name: {data['Speaker']}")

                

                if "Cancel" in data["Type"]:
                    logger.debug("Received cancel message, skipping playback.")
                    continue

                voice = self.db.get_npc_voice(data["Speaker"])
                logger.debug(f"Retrieved voice from DB for NPC {data['Speaker']}: {voice}")
                if not voice:
                    voice = self.determine_voice_gender(data)
                    self.db.add_npc_voice(data["Speaker"], voice)
                    logger.debug(f"Added voice '{voice}' for NPC '{data['Speaker']}' to the database.")

                start_time = time.time()
                self.v.say(text=data["Payload"], voice=voice, speed=self.speed)
                end_time = time.time()

                logger.info(f"\nVoice: '{voice}'\ntime: {end_time - start_time:.2f} seconds\nSpeaker: '{data['Speaker']}'\nDialog: '{data['Payload']}'")
                logger.debug(f"Time taken to generate speech: {end_time - start_time:.2f} seconds")



    def determine_voice_gender(self, response):
        # time how long this takes
        start_time = time.time()

        logger.debug(f"Determining voice gender for response: {response}")
        # Assign a random voice if NPC does not have one
        if response["Voice"]["Name"] == "Male":
            voice = random.choice(self.v.male_voices)
        elif response["Voice"]["Name"] == "Female":
            voice = random.choice(self.v.female_voices)
        else:
            voice = random.choice(self.v.male_voices)

        end_time = time.time()

        logger.debug(f"Assigned voice: {voice}")
        logger.debug(f"Time taken to determine voice gender: {end_time - start_time:.2f} seconds")

        return voice

class Voice:
    def __init__(
            self,
            repo_id:str="hexgrad/Kokoro-82M",
            lang_code:str='a',
            ):
        self.repo_id = repo_id
        self.lang_code = lang_code
        self.pipeline = KPipeline(lang_code=self.lang_code, repo_id=self.repo_id)
        self.voices = self._get_voices()
        self.male_voices = self._get_male_voices()
        self.female_voices = self._get_female_voices()

    def _get_voices(self):
        base_dir_path = snapshot_download(repo_id=self.repo_id)
        voices_path = f"{base_dir_path}/voices"
        return [ voice.replace(".pt","") for voice in os.listdir(voices_path)]

    def _get_female_voices(self):
        return [voice for voice in self.voices if "f_" in voice]

    def _get_male_voices(self):
        return [voice for voice in self.voices if "m_" in voice]

    def say(self, text:str, voice:str="af_heart", speed:float=1.35):
        audio_stream = self.pipeline(text=text, voice=voice, speed=speed)
        self.play(audio_stream)


    def play(self, stream, sample_rate:int=24000):
        for _, _, audio in stream:
            sd.play(audio, sample_rate)
            #sd.wait()




if __name__ == "__main__":
    import argparse
    args = argparse.ArgumentParser(description="FFXIV AI Voices Client")
    args.add_argument('--websocket-url', type=str, default='ws://127.0.0.1:1010/Messages', help='WebSocket server URL')
    args.add_argument('--speed', type=float, default=1.3, help='Speech speed multiplier')
    args.add_argument('--db-path', type=str, default='npc_voices.db', help='Path to the NPC voices database')
    args.add_argument('--debug', action='store_true', help='Enable debug logging')
    args = args.parse_args()

    # Set up logging
    logger = logging.getLogger(__name__)
    if args.debug:
        logging.basicConfig(level=logging.DEBUG, format='%(asctime)s - %(levelname)s - %(message)s')
    else:
        logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

    c = Client()
    asyncio.run(c.connect())
