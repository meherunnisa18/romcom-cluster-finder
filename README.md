# Romcom Cluster Finder
Static website (no server, no paid hosting). Open `index.html` through any web server, or deploy free:

## Free deploy option A: Netlify Drop (easiest, no git)
1. Go to https://app.netlify.com/drop (free account)
2. Drag this whole folder onto the page. You get a free `something.netlify.app` URL.

## Option B: GitHub Pages
1. Create a public repo, upload `index.html` and `data.js`.
2. Settings > Pages > Deploy from branch `main` / root. URL: `https://<user>.github.io/<repo>/`

## Run locally
`python -m http.server 8000` in this folder, then open http://localhost:8000
(double-clicking index.html also works now; data.js is loaded as a script)

## Rebuild data
`python build_model.py path/to/movies_metadata.csv data.json` (re-runs notebook Part 3 pipeline)
