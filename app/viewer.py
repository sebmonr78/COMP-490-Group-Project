"""Viewer: a run's window in the browser, carried through the website's own port.

Module      : viewer.py   (Design: Virtual Screen, browser side)
Date        : 2026-12-05
Programmer  : Sebastian

DESCRIPTION
    A simulation run "in the browser" draws on an invisible screen on the
    server, shared over VNC by x11vnc (virtual_screen.py). The browser shows
    it with noVNC, a VNC viewer written in JavaScript, which speaks VNC over a
    WebSocket.

    Before, the browser connected to a separate port per run (6080-6082),
    unencrypted and open to the whole network, with only the 8-character VNC
    password in the way. Now everything goes through the website's own port:

        GET /viewer/<port>/<file>        noVNC's own files (vnc.html, its
                                         scripts and pictures), from the
                                         server's noVNC folder
        WS  /viewer/<port>/websockify    the window itself: a WebSocket from
                                         the browser, bridged byte for byte to
                                         x11vnc on this machine

    so the window is:
        encrypted        with the rest of the site, once it runs on HTTPS
        behind login     both need the session cookie
        only yours       the run on <port> must be this login session's run
                         (simulations.viewer_for_session)
        only from here   the WebSocket must come from one of our own pages
                         (its Origin is this site), so another site can't
                         open your window with your cookie
    and the VNC password is still asked for on top.

    <port> is only the run's name here (each run's screen still has its own
    viewer port number); nothing listens on it outside the server any more.

IMPORTANT FUNCTIONS
    novnc_file(port, path, request) -> FileResponse
        In : the run's viewer port, the file asked for, the request.
        Out: the file. 404 if the run isn't this session's or there is no
             such file; never anything outside the noVNC folder.
    window(websocket, port) -> None
        In : the browser's WebSocket, the run's viewer port.
        Out: carries bytes both ways until either side closes. Closes with
             1008 (policy) if it isn't this session's run or another site.

ALGORITHMS
    The bridge is two copy loops, one each way, run together; when either
    ends (the browser closed the tab, or the run ended and x11vnc closed),
    the other is cancelled and both ends are closed. noVNC asks for the
    "binary" subprotocol (raw bytes in binary frames), which is exactly what
    the VNC stream is, so nothing is translated.
"""

import asyncio
from urllib.parse import urlsplit

from fastapi import APIRouter, HTTPException, Request, WebSocket
from fastapi.responses import FileResponse, RedirectResponse

import simulations
import virtual_screen

router = APIRouter()

# Set by main.py: the user id of a session cookie, or None
user_for_token = None

CHUNK = 64 * 1024


def _vnc_port(token, port):
    if not token or user_for_token is None or user_for_token(token) is None:
        return None
    return simulations.viewer_for_session(token, port)


@router.get("/viewer/{port}/")
def viewer_home(port: int):
    return RedirectResponse(f"/viewer/{port}/vnc.html")


@router.get("/viewer/{port}/{path:path}")
def novnc_file(port: int, path: str, request: Request):
    """noVNC's files, for this session's run only (see the top)."""
    token = request.cookies.get(simulations.SESSION_COOKIE)
    if _vnc_port(token, port) is None:
        raise HTTPException(status_code=404, detail="No window here")

    folder = virtual_screen.novnc_dir().resolve()
    wanted = (folder / (path or "vnc.html")).resolve()
    if folder not in wanted.parents or not wanted.is_file():
        raise HTTPException(status_code=404, detail="No such file")
    return FileResponse(wanted, headers={"Cache-Control": "no-store"})


@router.websocket("/viewer/{port}/websockify")
async def window(websocket: WebSocket, port: int):
    """The run's window: browser WebSocket <-> x11vnc, both ways (see the top)."""
    token = websocket.cookies.get(simulations.SESSION_COOKIE)
    origin = websocket.headers.get("origin")
    host = (websocket.headers.get("host") or "").lower()
    vnc_port = _vnc_port(token, port)

    if vnc_port is None or (origin and urlsplit(origin).netloc.lower() != host):
        await websocket.close(code=1008)
        return

    try:
        reader, writer = await asyncio.open_connection("127.0.0.1", vnc_port)
    except OSError:
        await websocket.close(code=1011)
        return

    offered = websocket.scope.get("subprotocols") or []
    await websocket.accept(subprotocol="binary" if "binary" in offered else None)

    async def browser_to_vnc():
        while True:
            message = await websocket.receive()
            if message["type"] == "websocket.disconnect":
                return
            data = message.get("bytes")
            if data is None and message.get("text") is not None:
                data = message["text"].encode("latin-1", "replace")
            if data:
                writer.write(data)
                await writer.drain()

    async def vnc_to_browser():
        while True:
            data = await reader.read(CHUNK)
            if not data:
                return
            await websocket.send_bytes(data)

    tasks = [asyncio.create_task(browser_to_vnc()), asyncio.create_task(vnc_to_browser())]
    try:
        await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
    finally:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        writer.close()
        try:
            await websocket.close()
        except Exception:
            pass                      # the browser had already gone
