"""Launch unmodified Foul Play against a private --no-security Showdown server (no public login)."""
import asyncio, os, sys
SRC = os.environ["FP_SRC"]; os.chdir(SRC); sys.path.insert(0, SRC)
from fp.main import run_foul_play
from fp.websocket_client import PSWebsocketClient
async def login(self):
    await self.get_id_and_challstr(); await self.send_message("", [f"/trn {self.username},0,"]); await asyncio.sleep(1); return self.username
PSWebsocketClient.login = login
asyncio.run(run_foul_play())