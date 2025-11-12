import hashlib
import json
import time
from datetime import datetime
from typing import Dict, List, Optional

class Block:
    def __init__(self, index: int, timestamp: float, data: Dict, previous_hash: str):
        self.index = index
        self.timestamp = timestamp
        self.data = data
        self.previous_hash = previous_hash
        self.hash = self.calculate_hash()

    def calculate_hash(self) -> str:
        block_string = json.dumps({
            "index": self.index,
            "timestamp": self.timestamp,
            "data": self.data,
            "previous_hash": self.previous_hash
        }, sort_keys=True)
        return hashlib.sha256(block_string.encode()).hexdigest()

class Blockchain:
    def __init__(self):
        self.chain: List[Block] = [self.create_genesis_block()]

    def create_genesis_block(self) -> Block:
        return Block(0, time.time(), {"message": "Genesis Block"}, "0")

    def get_latest_block(self) -> Block:
        return self.chain[-1]

    def add_block(self, data: Dict) -> Block:
        previous_block = self.get_latest_block()
        new_block = Block(
            previous_block.index + 1,
            time.time(),
            data,
            previous_block.hash
        )
        self.chain.append(new_block)
        return new_block

    def is_chain_valid(self) -> bool:
        for i in range(1, len(self.chain)):
            current_block = self.chain[i]
            previous_block = self.chain[i-1]

            if current_block.hash != current_block.calculate_hash():
                return False

            if current_block.previous_hash != previous_block.hash:
                return False

        return True

    def find_block_by_hash(self, hash_value: str) -> Optional[Block]:
        for block in self.chain:
            if block.hash == hash_value:
                return block
        return None

class MediaVerification:
    def __init__(self):
        self.blockchain = Blockchain()

    def store_media_hash(self, file_path: str, metadata: Dict) -> str:
        """Store media file hash and metadata in blockchain."""
        with open(file_path, 'rb') as f:
            file_hash = hashlib.sha256(f.read()).hexdigest()

        block_data = {
            "file_hash": file_hash,
            "file_path": file_path,
            "timestamp": datetime.now().isoformat(),
            "metadata": metadata
        }

        block = self.blockchain.add_block(block_data)
        return block.hash

    def verify_media(self, file_path: str, block_hash: str) -> Dict:
        """Verify if media file matches stored hash."""
        with open(file_path, 'rb') as f:
            current_hash = hashlib.sha256(f.read()).hexdigest()

        block = self.blockchain.find_block_by_hash(block_hash)
        if not block:
            return {
                "verified": False,
                "error": "Block not found"
            }

        stored_hash = block.data["file_hash"]
        return {
            "verified": current_hash == stored_hash,
            "stored_hash": stored_hash,
            "current_hash": current_hash,
            "timestamp": block.data["timestamp"],
            "metadata": block.data["metadata"]
        }

    def get_media_history(self, file_path: str) -> List[Dict]:
        """Get all blockchain entries for a specific media file."""
        history = []
        for block in self.blockchain.chain[1:]:  # Skip genesis block
            if block.data.get("file_path") == file_path:
                history.append({
                    "block_hash": block.hash,
                    "timestamp": block.data["timestamp"],
                    "metadata": block.data["metadata"]
                })
        return history 