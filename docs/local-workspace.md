# Local workspace

`VEO_MATCH_DATA_ROOT` selects the directory for match assets and generated data. The default is `~/.local/share/VeoMatchLab`. Each match keeps media, calibration and metadata under `matches/`. The rest of the root can hold analysis outputs, models, experiments and importer diagnostics. `VEO_REFERENCE_CALIBRATIONS_ROOT` can point to a separate directory of reference calibration files.

When the browser runs on another computer on a trusted LAN, Vite can serve the frontend on the host's LAN address at port 5173. Vite also proxies `/api` to FastAPI on loopback. Keep the backend on loopback.

For the local geometry and app checks:

```bash
.venv/bin/python -m pytest tests
cd web_app/frontend
npm test
npm run build
```

The small [test fixtures](../tests/fixtures) are for repeatable geometry checks. [reference](../reference) contains the WebGL references. See [match data architecture](MATCH_DATA_ARCHITECTURE.md) for the reasoning behind the storage layout.
