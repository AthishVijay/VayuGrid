# Security Policy

VayuGrid fetches only public air-quality and weather data (KSPCB, CPCB via data.gov.in, Open-Meteo)
and stores it locally in SQLite, or in TimescaleDB/Redis in production mode. Optional API keys
(data.gov.in, OpenAQ, Mapbox, Ola Maps, Gemini) are read from `.env`, which is never committed.
Server-side keys (data.gov.in, OpenAQ, Gemini) never reach the browser; `VITE_*` basemap keys do,
so restrict them to your own domains in the provider's console.

## Reporting a vulnerability

If you find a security issue (for example, a way to make the API read or write outside its data
directory, an injection through scraped content, or a key leaking into logs or responses), please
**do not open a public issue**. Report it privately through GitHub's
[private vulnerability reporting](https://github.com/AthishVijay/VayuGrid/security/advisories/new).

Please include steps to reproduce and the commit you tested. Never include your `.env` or API keys
in a report.

## Disclaimer

AQI values are model estimates for research and awareness. They are not an official air-quality
advisory; for official readings refer to CPCB and KSPCB.
