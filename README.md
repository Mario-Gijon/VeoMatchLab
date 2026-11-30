# VeoMatchLab

A local workspace for reviewing Veo football matches and checking where an image point lands on the pitch. The app plays the available match views and lets you compare the calibrated projection with visible field markings.

The [web app](web_app) handles the match library, playback and overlays. [geometry](geometry) contains the camera and field maths used by those views. [analytics_service](analytics_service/README.md) records the intended boundary for future analysis. It is currently a design document; there is no player detection or tracking service behind it.

## Run locally

Create a Python environment, install the backend dependencies and start FastAPI from the repository root:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r web_app/backend/requirements-dev.txt
VEO_MATCH_DATA_ROOT="$HOME/VeoMatchLab-data" \
  python -m uvicorn web_app.backend.app.main:app --host 127.0.0.1 --port 8000
```

In another terminal:

```bash
cd web_app/frontend
npm ci
npm run dev -- --host 127.0.0.1
```

Open [localhost:5173](http://localhost:5173). Import or add match assets you are authorised to use. Keep the match data directory outside the checkout so it survives a fresh clone.

## Further reading

- [Local storage and checks](docs/local-workspace.md)
- [Geometry foundation](docs/VEO_GEOMETRY_FOUNDATION.md)
- [Tracking view geometry](docs/TRACKING_GEOMETRY.md)
