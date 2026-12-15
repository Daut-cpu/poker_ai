"""FastAPI backend + static web UI (spec section 10)."""
from __future__ import annotations

import asyncio
import json
import threading
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from ..app.session import AssistantSession
from ..capture.screen import Region
from ..core.cards import CardParseError, parse_cards
from ..poker_math.equity import EquityError, calculate_equity
from ..poker_math.ranges import Range, RangeParseError

STATIC = Path(__file__).parent / "static"


class ManualInput(BaseModel):
    hero_cards: Optional[str] = None
    board: Optional[str] = None
    pot: Optional[float] = None
    to_call: Optional[float] = None
    hero_stack: Optional[float] = None
    villain_stack: Optional[float] = None
    opponents: Optional[int] = None
    position: Optional[str] = None
    villain_position: Optional[str] = None
    big_blind: Optional[float] = None
    new_hand: bool = False


class ChatIn(BaseModel):
    text: str


class CaptureIn(BaseModel):
    monitor: int = 1
    left: Optional[int] = None
    top: Optional[int] = None
    width: Optional[int] = None
    height: Optional[int] = None
    fps: float = 4.0


class EquityIn(BaseModel):
    hero: str
    board: str = ""
    villains: list[str] = ["random"]
    dead: str = ""


def create_app(session: AssistantSession | None = None) -> FastAPI:
    sess = session or AssistantSession()
    clients: set[asyncio.Queue] = set()
    loop_holder: dict[str, Any] = {}

    @asynccontextmanager
    async def lifespan(_app):
        loop_holder["loop"] = asyncio.get_running_loop()
        yield
        sess.stop_capture()

    app = FastAPI(title="Poker AI Assistant", version="1.0", lifespan=lifespan)
    app.state.session = sess
    app.state.demo = None
    demo_lock = threading.Lock()

    def push(msg: dict) -> None:
        loop = loop_holder.get("loop")
        if not loop:
            return
        data = json.dumps(msg, default=str, ensure_ascii=False)
        for q in list(clients):
            loop.call_soon_threadsafe(q.put_nowait, data)

    sess.subscribe(push)

    @app.get("/")
    def index():
        return FileResponse(STATIC / "index.html")

    app.mount("/static", StaticFiles(directory=STATIC), name="static")

    @app.get("/api/state")
    def state():
        return JSONResponse(json.loads(json.dumps({
            "state": sess.tracker.state.as_dict(), "analysis": sess.last_analysis, "observation": sess.last_observation,
            "status": sess.status(), "events": list(sess.events)[-50:]}, default=str)))

    @app.post("/api/manual")
    def manual(m: ManualInput):
        try:
            hero = parse_cards(m.hero_cards) if m.hero_cards else None
            board = parse_cards(m.board) if m.board is not None else None
        except CardParseError as e:
            raise HTTPException(400, str(e))
        if hero is not None and len(hero) != 2:
            raise HTTPException(400, "Нужно ровно 2 карты Hero")
        if board is not None and len(board) not in (0, 3, 4, 5):
            raise HTTPException(400, "Борд: 0, 3, 4 или 5 карт")
        if m.new_hand:
            sess.tracker.reset()
        sess.tracker.set_manual(hero_cards=hero, board=board, pot=m.pot, to_call=m.to_call, hero_stack=m.hero_stack,
                                villain_stack=m.villain_stack, opponents=m.opponents or (None if sess.tracker.state.opponents() else 1),
                                position=m.position, villain_position=m.villain_position, big_blind=m.big_blind)
        return {"state": sess.tracker.state.as_dict(), "analysis": json.loads(json.dumps(sess.analyze_now(), default=str))}

    @app.post("/api/analyze")
    def analyze():
        return JSONResponse(json.loads(json.dumps(sess.analyze_now(), default=str)))

    @app.post("/api/chat")
    def chat(c: ChatIn):
        r = sess.chat.ask(c.text)
        sess.schedule_analysis(force=True)
        return JSONResponse(json.loads(json.dumps(r, default=str)))

    @app.get("/api/chat/history")
    def chat_history(all_hands: bool = False):
        msgs = sess.chat.history if all_hands else sess.chat.hand_messages()
        return [m.as_dict() for m in msgs]

    @app.post("/api/frame")
    async def frame(file: UploadFile = File(...)):
        data = np.frombuffer(await file.read(), np.uint8)
        img = cv2.imdecode(data, cv2.IMREAD_COLOR)
        if img is None:
            raise HTTPException(400, "Не удалось прочитать изображение")
        sess.process_frame(img)
        return {"state": sess.tracker.state.as_dict(), "observation": sess.last_observation}

    @app.get("/api/frame.jpg")
    def frame_jpg():
        if sess.last_frame is None:
            raise HTTPException(404, "Кадров ещё нет")
        ok, buf = cv2.imencode(".jpg", sess.last_frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
        return Response(buf.tobytes(), media_type="image/jpeg", headers={"Cache-Control": "no-store"})

    @app.post("/api/capture/start")
    def capture_start(c: CaptureIn):
        if sess.pipeline is None:
            raise HTTPException(400, "Не загружен профиль стола")
        app.state.demo = None
        region = sess.region or Region(monitor=c.monitor)
        if c.width and c.height:
            region = Region(c.monitor, c.left or 0, c.top or 0, c.width, c.height)
            region.save()
        try:
            sess.start_capture(region, fps=c.fps)
        except Exception as e:  # e.g. no display
            raise HTTPException(500, f"Захват экрана недоступен: {e}")
        return sess.status()

    @app.post("/api/capture/stop")
    def capture_stop():
        sess.stop_capture()
        return sess.status()

    @app.get("/api/status")
    def status():
        return sess.status()

    @app.post("/api/demo/step")
    def demo_step():
        """Advance the built-in table simulator by one snapshot (no real poker client needed)."""
        from ..simulator.renderer import render_table
        from ..simulator.script import HandScript
        with demo_lock:
            return _demo_step(render_table, HandScript)

    def _demo_step(render_table, HandScript):
        if app.state.demo is None:
            app.state.demo = {"script": HandScript(seed=7), "it": None}
        d = app.state.demo
        for _ in range(2):
            try:
                if d["it"] is None:
                    raise StopIteration
                snap = next(d["it"])
                break
            except StopIteration:
                d["it"] = d["script"].hand()
        img = render_table(snap, (1280, 720), sess.profile)
        sess.process_frame(img)
        sess.process_frame(img)  # two frames: state confirmation needs stable frames
        return {"state": sess.tracker.state.as_dict(), "observation": sess.last_observation}

    @app.post("/api/equity")
    def equity(e: EquityIn):
        try:
            res = calculate_equity(parse_cards(e.hero), [Range.parse(v) for v in e.villains], parse_cards(e.board),
                                   parse_cards(e.dead))
        except (CardParseError, RangeParseError, EquityError) as ex:
            raise HTTPException(400, str(ex))
        return res.as_dict()

    @app.get("/api/opponents")
    def opponents():
        return sess.opponents.as_dict()

    @app.get("/api/hands")
    def hands():
        return [h.__dict__ for h in sess.tracker.history]

    @app.websocket("/ws")
    async def ws(sock: WebSocket):
        await sock.accept()
        q: asyncio.Queue = asyncio.Queue(maxsize=200)
        clients.add(q)
        try:
            while True:
                msg = await q.get()
                await sock.send_text(msg)
        except (WebSocketDisconnect, RuntimeError):
            pass
        finally:
            clients.discard(q)

    return app
