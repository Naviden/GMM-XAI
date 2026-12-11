# GMM-XAI explanation generator

This directory contains a dependency-free browser tool for generating global,
local, contrastive, and counterfactual GMM-XAI explanations. Reviewers can edit
a synthetic mixed-feature instance and generate each explanation without
installing Python or R.

The illustrative black box and class profiles are embedded in the page. Profile
distances, similarities, contrastive evidence, and counterfactual search are
computed live in JavaScript. Live fitting on arbitrary data remains in the
repository's Streamlit research gym.

## Preview locally

```bash
cd reviewer-demo
python3 -m http.server 4173
```

Open <http://127.0.0.1:4173>.

## Deploy to Vercel

From the repository root:

```bash
npx vercel --cwd reviewer-demo
```

For a production deployment:

```bash
npx vercel --cwd reviewer-demo --prod
```

No environment variables or server-side services are required.
