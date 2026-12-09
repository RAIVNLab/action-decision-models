# Action Decision Models — companion blog

Simplified companion to [arXiv:2612.11711v1](https://arxiv.org/pdf/2612.11711v1).

## Preview

Open `dist/index.html`, or run:

```sh
python3 -m http.server 4173 --bind 127.0.0.1 --directory dist
```

All fonts, figures, and scripts are local. Albert Sans is used throughout the page. No runtime dependencies are needed.

## Verification

```sh
npm ci --ignore-scripts
npm run build:figures
npm run check
npm test
```

jsdom is used only for tests. Browser previews additionally check tab interactions, animation, citation visibility, and desktop/mobile layout.

## Hosting

Expected URL: https://raivnlab.github.io/action-decision-models/.

The repository-level `.github/workflows/pages.yml` verifies this directory and uploads only `website/dist/` as the Pages artifact. The deployment job runs only when the repository is public.

Enable **Settings → Pages → GitHub Actions** once; pushes to `main` then verify and deploy the site.
