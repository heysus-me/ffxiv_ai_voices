import sqlite3
import os

class NPCVoiceDB:
    def __init__(self, db_path: str):
        self.db_path = db_path
        self.initialize_db()

    def initialize_db(self,):
        '''
        Initialize the NPC voices database.
        Creates the npc_voices table if it does not exist.
        '''
        # if db file does not exist, it will be created
        if os.path.exists(self.db_path) is False:
            open(self.db_path, 'w').close()
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor() 
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS npc_voices (
                    npc_id TEXT PRIMARY KEY,
                    voice TEXT NOT NULL
                )
            ''')
            conn.commit()
            conn.close()

    def add_npc_voice(self, speaker: str, voice: str):
        '''Add or update an NPC voice in the database.
        Args:
            db_path: Path to the SQLite database file.
            npc_id: Unique identifier for the NPC.
            voice: Voice identifier to associate with the NPC.
        '''
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute('''
            INSERT OR REPLACE INTO npc_voices (npc_id, voice)
            VALUES (?, ?)
        ''', (speaker, voice))
        conn.commit()
        conn.close()

    def get_npc_voice(self, speaker: str) -> str | None:
        '''Retrieve the voice associated with an NPC.
        Args:
            db_path: Path to the SQLite database file.
            npc_id: Unique identifier for the NPC.
            Returns:
                The voice identifier if found, else None.'''

        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute('''
            SELECT voice FROM npc_voices WHERE npc_id = ?
        ''', (speaker,))
        result = cursor.fetchone()
        conn.close()
        return result[0] if result else None

    def remove_npc_voice(self, speaker: str):
        '''Remove an NPC voice from the database.
        Args:
            npc_id: Unique identifier for the NPC.
        '''
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute('''
            DELETE FROM npc_voices WHERE npc_id = ?
        ''', (speaker,))
        conn.commit()
        conn.close()
