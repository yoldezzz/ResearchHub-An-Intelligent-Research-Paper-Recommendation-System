# Step 9: website

## Run it

```bash
npm --prefix frontend ci
npm --prefix frontend run build
python scripts/serve.py      # http://127.0.0.1:8000
```

FastAPI serves the built site, so one program runs everything. The site can be built before or after the server starts.
While editing the site, keep `serve.py` running and use `npm --prefix frontend run dev`, which reloads on each change.

## Pages and requirements

| Page | What it does | Requirement it covers |
|---|---|---|
| Welcome | Register, log in, or open one of five demo profiles | Accounts; different researcher profiles |
| For you | Top 10 with reasons, why the top five are in this order, more variety, topic filter, save, not interested | Hybrid recommendations, explanations, diversity, cold start |
| Discover | Topics the user does not read yet, with papers | Topic discovery |
| Trending | Growing topics, 40-slice history, forecast, recent papers | Trends and time series |
| Explore | Search by words or tag; filter by field and topic; sort by match, saves, citation links or newest | Search, browse, filter, most cited |
| Paper | Abstract, tags, papers close in meaning, citation links | Browse |
| Library | Saved papers, read or unread, remove | Library |
| Interests | Interests detected from the library; follow or hide topics; keywords; matching papers | Inspect and update interests |
| Compare | Content, collaborative and hybrid lists side by side, with overlap | Comparison of approaches |
| Results | Measured quality, cold start, speed and memory | Dashboard |

## Choices

- **People / Text bar.** The hybrid score is a sum, so it can be shown as two parts: *People* = matrix factorization + user KNN + item KNN,
  *Text* = TF-IDF + MiniLM. The numbers are the real weighted scores, not percentages. A negative part is written but has no bar.
  The bar is hidden on the Interests list, because that list is chosen from text only.
- **Filled and hollow bullets.** A filled bullet is a signal the model used. A hollow one is a supporting fact.
- **Trends are about interest.** The dataset has no dates, and the page says so.
- **No invented data.** Results reads the files in `reports/`. Demo papers start as unread because the dataset does not record reading.
- The login token is kept in the browser's local storage. This is simple and fits a local demo; a public site should use an HTTP-only cookie.

## Built on

React, React Router, Vite, Lucide icons, and the Newsreader and Instrument Sans fonts (all open source, bundled locally: no outside request
when the site runs). The charts are our own SVG and CSS.

## Checks

The site was driven in Microsoft Edge with Playwright: all pages on desktop (light and dark) and at phone width, without sideways scrolling or
script errors, and one complete new-user journey (register, choose topics, save three papers, receive ten recommendations that exclude them,
dismiss and undo, hide a topic, add a keyword, search, log out, log in). These browser checks were run by hand and are not part of `pytest`.
It was not tested in Firefox or Safari, nor with real users.
