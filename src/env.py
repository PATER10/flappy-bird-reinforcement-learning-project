import json
import socket
import numpy as np


class FlappyUnityEnv:
    """Środowisko komunikujące się z silnikiem Unity 6 przez gniazdo TCP."""

    def __init__(self, host: str = "127.0.0.1", port: int = 5005, normalize_rewards: bool = False):
        self.host = host
        self.port = port
        self.normalize_rewards = normalize_rewards
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self.sock.connect((self.host, self.port))
        self.file = self.sock.makefile("r", encoding="utf-8")

        self.state_dim = 4
        self.action_dim = 2

    def reset(self) -> np.ndarray:
        self.sock.sendall(b"RESET\n")
        data = self._receive_json()
        return np.array(data["state"], dtype=np.float32)

    def step(self, action: int):
        assert action in (0, 1), f"Niepoprawna akcja: {action}"
        self.sock.sendall(f"{action}\n".encode("utf-8"))
        data = self._receive_json()

        next_state = np.array(data["state"], dtype=np.float32)
        reward = float(data["reward"])
        done = bool(data["done"])
        info = {"score": int(data["score"])}

        # Opcjonalne skalowanie nagród (+1.0 / +0.01 / -1.0) pod eksperyment E1
        if self.normalize_rewards:
            reward = reward / 100.0 if reward < 0 else reward / 10.0

        return next_state, reward, done, info

    def _receive_json(self) -> dict:
        line = self.file.readline()
        if not line:
            raise ConnectionError("Połączenie z Unity zostało przerwane.")
        return json.loads(line)

    def close(self):
        try:
            self.file.close()
            self.sock.close()
        except OSError:
            pass