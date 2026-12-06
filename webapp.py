import asyncio
import threading
import uuid
import webbrowser
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, Request, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

import app as pipeline_app


ROOT = Path(__file__).resolve().parent
WEB_DIR = ROOT / 'web'
DATA_DIR = ROOT / 'data_cache'
UPLOAD_DIR = DATA_DIR / 'web_uploads'
MAX_UPLOAD_BYTES = 100 * 1024 * 1024
ALLOWED_ORIGINS = {'http://127.0.0.1:8000', 'http://localhost:8000'}
RUN_LOCK = asyncio.Lock()

server = FastAPI(title='Portfolio Intelligence', docs_url=None, redoc_url=None, openapi_url=None)
server.mount('/static', StaticFiles(directory=WEB_DIR), name='static')


@server.get('/')
async def index():
    return FileResponse(WEB_DIR / 'index.html')


@server.get('/api/health')
async def health():
    return {'status': 'ok'}


def _validate_upload(kind, path):
    if kind == 'prices':
        rows = pipeline_app.load_prices(str(path))
        if not rows:
            raise ValueError('The price CSV has no valid rows.')
        return {'rows': len(rows), 'symbols': sorted({row.symbol for row in rows})}
    rows = pipeline_app.load_news(str(path), [])
    if not rows:
        raise ValueError('The news CSV has no valid rows.')
    return {'rows': len(rows), 'symbols': sorted({row.symbol for row in rows})}


@server.post('/api/upload/{kind}')
async def upload_csv(kind: str, request: Request, file: UploadFile = File(...)):
    if request.headers.get('origin') not in ALLOWED_ORIGINS:
        raise HTTPException(status_code=403, detail='Uploads are accepted only from this local app.')
    if kind not in ('prices', 'news', 'gdelt'):
        raise HTTPException(status_code=404, detail='Unknown CSV type.')
    allowed = {'.csv'} if kind != 'gdelt' else {'.csv', '.tsv', '.txt', '.zip'}
    if not file.filename or Path(file.filename).suffix.lower() not in allowed:
        raise HTTPException(status_code=400, detail='Choose a supported CSV or GDELT ZIP file.')
    content = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(content) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail='Upload limit is 100 MB.')
    if not content:
        raise HTTPException(status_code=400, detail='The selected CSV is empty.')

    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    suffix = Path(file.filename).suffix.lower() if kind == 'gdelt' else '.csv'
    path = UPLOAD_DIR / ('%s-%s%s' % (kind, uuid.uuid4().hex, suffix))
    path.write_bytes(content)
    try:
        metadata = {'rows': 0, 'symbols': []} if kind == 'gdelt' else await asyncio.to_thread(_validate_upload, kind, path)
    except Exception as exc:
        path.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {'path': str(path), 'filename': Path(file.filename).name, **metadata}


def _source_path(value, label):
    if value == 'demo':
        return 'demo'
    if not isinstance(value, str) or not value:
        raise ValueError('%s source must be demo or a selected CSV.' % label)
    path = Path(value).resolve()
    try:
        path.relative_to(DATA_DIR.resolve())
    except ValueError as exc:
        raise ValueError('%s CSV must be uploaded or downloaded through this app.' % label) from exc
    if not path.is_file() or path.suffix.lower() != '.csv':
        raise ValueError('%s CSV is missing or invalid.' % label)
    return str(path)


async def _run_pipeline(websocket, payload):
    if RUN_LOCK.locked():
        await websocket.send_json({'type': 'error', 'message': 'A pipeline run is already in progress.'})
        return
    async with RUN_LOCK:
        settings = payload.get('settings')
        if not isinstance(settings, dict):
            await websocket.send_json({'type': 'error', 'message': 'Pipeline settings are missing.'})
            return
        try:
            settings = dict(settings)
            settings['prices'] = _source_path(settings.get('prices', 'demo'), 'Price')
            settings['news'] = _source_path(settings.get('news', 'demo'), 'News')
        except ValueError as exc:
            await websocket.send_json({'type': 'error', 'message': str(exc)})
            return

        await websocket.send_json({'type': 'progress', 'message': 'Preparing model pipeline…'})
        loop = asyncio.get_running_loop()
        events = asyncio.Queue()
        connected = True

        def publish(event):
            if connected:
                loop.call_soon_threadsafe(events.put_nowait, event)

        def worker():
            try:
                import engine

                result = engine.run(
                    settings,
                    bool(payload.get('llm')),
                    lambda message: publish({'type': 'log', 'message': str(message)}),
                    lambda name, epoch, train, validation: publish({
                        'type': 'loss',
                        'model': str(name),
                        'epoch': int(epoch),
                        'train': float(train),
                        'validation': float(validation),
                    }),
                    pipeline_app.local_qwen_json,
                    pipeline_app.load_prices,
                    pipeline_app.load_news,
                    pipeline_app.parse_day,
                )
                publish({'type': 'result', 'data': result['dashboard']})
            except Exception as exc:
                publish({'type': 'error', 'message': str(exc)})
            finally:
                publish({'type': 'job_complete'})
                publish(None)

        task = asyncio.create_task(asyncio.to_thread(worker))
        try:
            while True:
                event = await events.get()
                if event is None:
                    break
                try:
                    await websocket.send_json(event)
                except WebSocketDisconnect:
                    connected = False
                    break
        finally:
            await task


async def _download_prices(websocket, payload):
    await websocket.send_json({'type': 'progress', 'message': 'Loading adjusted historical prices…'})
    try:
        result = await asyncio.to_thread(
            pipeline_app.download_prices,
            str(payload.get('tickers', '')),
            str(payload.get('start', '')),
            str(payload.get('end', '')),
            bool(payload.get('refresh')),
        )
        path, rows, cached = result
        await websocket.send_json({
            'type': 'prices_downloaded',
            'path': str(path),
            'rows': len(rows),
            'symbols': sorted({row.symbol for row in rows}),
            'start': str(min(row.day for row in rows)),
            'end': str(max(row.day for row in rows)),
            'cached': cached,
        })
    except Exception as exc:
        await websocket.send_json({'type': 'error', 'message': str(exc)})


async def _download_news(websocket, payload):
    await websocket.send_json({'type': 'progress', 'message': 'Loading selected news sources…'})
    try:
        tickers = str(payload.get('tickers', ''))
        mode = str(payload.get('mode', 'Yahoo only'))
        combined, notices, cached = [], [], False
        if mode in ('GDELT + Yahoo', 'GDELT only'):
            gdelt_value = str(payload.get('gdelt_path', '')).strip()
            aliases = {}
            for item in str(payload.get('aliases', '')).split(';'):
                if '=' in item:
                    key, value = item.split('=', 1)
                    aliases.setdefault(key.strip().upper(), []).append(value.strip())
            if gdelt_value:
                gdelt_path = Path(gdelt_value).resolve()
                try:
                    gdelt_path.relative_to(DATA_DIR.resolve())
                except ValueError as exc:
                    raise ValueError('GDELT files must be uploaded through this app.') from exc
                from gdelt_source import import_news
                _, gdelt_rows, _, gdelt_notices = await asyncio.to_thread(
                    import_news, gdelt_path, tickers, str(payload.get('start', '')), str(payload.get('end', '')), aliases)
            else:
                from gdelt_source import download_news as download_gdelt_news
                _, gdelt_rows, _, gdelt_notices = await asyncio.to_thread(
                    download_gdelt_news, tickers, str(payload.get('start', '')), str(payload.get('end', '')),
                    bool(payload.get('refresh')), aliases, None, str(payload.get('sampling', 'monthly')))
            combined.extend(gdelt_rows); notices.extend(gdelt_notices)
        if mode in ('GDELT + Yahoo', 'Yahoo only'):
            from news_source import download_news
            _, yahoo_rows, yahoo_cached, yahoo_notices = await asyncio.to_thread(
                download_news, tickers, int(payload.get('count', 20)), bool(payload.get('refresh')))
            combined.extend(yahoo_rows); notices.extend(yahoo_notices); cached = yahoo_cached and mode == 'Yahoo only'
        rows = list({(r['date'], r['symbol'], r['headline'].casefold()): r for r in combined}.values())
        rows.sort(key=lambda r: (r['date'], r['symbol'], r['headline']))
        if not rows:
            raise ValueError('No usable headlines returned by the selected source(s).')
        from gdelt_source import write_rows
        path = DATA_DIR / 'news' / ('combined-' + uuid.uuid4().hex + '.csv')
        await asyncio.to_thread(write_rows, path, rows)
        await websocket.send_json({
            'type': 'news_downloaded',
            'path': str(path),
            'rows': len(rows),
            'symbols': sorted({row['symbol'] for row in rows}),
            'start': rows[0]['date'],
            'end': rows[-1]['date'],
            'cached': cached,
            'notices': notices,
            'preview': rows[:12],
        })
    except Exception as exc:
        await websocket.send_json({'type': 'error', 'message': str(exc)})


@server.websocket('/ws')
async def websocket_endpoint(websocket: WebSocket):
    if websocket.headers.get('origin') not in ALLOWED_ORIGINS:
        await websocket.close(code=1008)
        return
    await websocket.accept()
    await websocket.send_json({'type': 'connected'})
    try:
        while True:
            payload = await websocket.receive_json()
            if not isinstance(payload, dict):
                await websocket.send_json({'type': 'error', 'message': 'Expected a JSON action.'})
                continue
            action = payload.get('action')
            if action == 'run':
                await _run_pipeline(websocket, payload)
            elif action == 'download_prices':
                await _download_prices(websocket, payload)
            elif action == 'download_news':
                await _download_news(websocket, payload)
            else:
                await websocket.send_json({'type': 'error', 'message': 'Unknown action.'})
    except WebSocketDisconnect:
        return


def serve():
    import uvicorn

    address = 'http://127.0.0.1:8000'
    threading.Timer(0.8, lambda: webbrowser.open_new_tab(address)).start()
    uvicorn.run(server, host='127.0.0.1', port=8000, log_level='info')


if __name__ == '__main__':
    serve()
