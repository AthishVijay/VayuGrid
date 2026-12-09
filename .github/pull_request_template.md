## Summary

<!-- What does this change and why? -->

## Checklist

- [ ] Tests pass: `.venv/bin/pytest -q`
- [ ] Frontend builds: `cd frontend && npm run build`
- [ ] NAQI unit discipline kept: data.gov.in values stay `naqi_subindex`; breakpoints only on `concentration`
- [ ] No leakage: held-out LOSO station masked from inputs and loss; scalers fitted on training folds only
- [ ] The 15-min loop still only updates dynamic tensors (no OSM re-download)
- [ ] README / CHANGELOG updated if user-facing
