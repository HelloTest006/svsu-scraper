# svsu-scraper

GitHub Actions scraping workers for the SVSUltra dataset.

- `scripts/gh_scrape.py` — stateless shard worker: archive.org metadata → URL ffprobe (skip non-48k) →
  download → native-48k spectral gate → wave tar upload to the HF dataset repo
  (`hello-test1/SVSUltra-48k`).
- `scripts/gh_merge_manifests.py` — merges `manifest/pieces/*.parquet` into
  `manifest/{waves,sources}.parquet`.
- `src/svsu/` — native-48k spectral gate + ffprobe helpers.
- `.github/workflows/scrape.yml` — manual-dispatch workflow (shards matrix + merge job).

State on the HF repo: `state/item_pool.parquet` (candidate items), `state/claims/*.jsonl`
(item claims), `manifest/pieces/` (per-run manifest pieces), `raw/<pool>/wave-*.tar`.

Secret required: `HF_TOKEN` (write access to the dataset repo).
