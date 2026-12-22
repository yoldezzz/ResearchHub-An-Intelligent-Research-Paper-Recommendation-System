# Step 9: website

## Run it

```bash
npm --prefix frontend ci
npm --prefix frontend run build
python scripts/serve.py      # http://127.0.0.1:8000
```

FastAPI serves the built site, so one program runs everything. The site can be built before or after the server starts.
While editing the site, keep `serve.py` running and use `npm --prefix frontend run dev`, which reloads on each change.

## Two kinds of account

**Readers** see papers and short reasons. **The administrator** sees how the system works. The server enforces this: a reader who calls an
administrator address gets error 403, and scores are never sent to readers.

Create the administrator once (the password is typed by you and stored only as a hash), then log in on the normal page:

```bash
python scripts/create_admin.py
```

### Reader pages

| Page | What it does | Requirement it covers |
|---|---|---|
| Welcome | Register, log in, or open one of five demo profiles | Accounts; different researcher profiles |
| First visit | Choose preferred subjects (required) and describe a background (optional), which suggests subjects | Cold start, interests |
| For you | Top 10 with reasons, more variety, topic filter, save, like, watchlist, not interested | Hybrid recommendations, explanations, diversity |
| Discover | Topics the reader does not read yet, with papers | Topic discovery |
| Trending | Growing topics and recent papers about them | Trends |
| Explore | Search by words or tag; filter by field and topic; sort by match, saves, citation links or newest | Search, browse, filter, most cited |
| Paper | Abstract, tags, papers close in meaning, citation links | Browse |
| Library | Saved, liked and watchlist papers | Library |
| Interests | Interests learned from the lists; background, keywords, topics to follow or hide; matching papers | Inspect and update interests |

### Administrator pages

| Page | What it does | Requirement it covers |
|---|---|---|
| Results | Totals of use, model quality, cold start, speed and memory | Dashboard |
| How it decides | For a dataset researcher: detected interests, weights, scores, order of the top five, and the three approaches side by side | Explanations, comparison of approaches |
| Trends | 40-slice history and forecast of growing and shrinking topics | Time series and forecasting |

The administrator cannot open the lists of real accounts, only totals and anonymous dataset researchers.

## Choices

- **People / Text bar (administrator).** The hybrid score is a sum, so it can be shown as two parts: *People* = matrix factorization + user KNN
  + item KNN, *Text* = TF-IDF + MiniLM. The numbers are the real weighted scores, not percentages. A negative part is written but has no bar.
- **Filled and hollow bullets.** A filled bullet is a signal the model used. A hollow one is a supporting fact.
- **Trends are about interest.** The dataset has no dates, and the page says so.
- **No invented data.** Results reads the files in `reports/`. Demo papers start as unread because the dataset does not record reading.
- The login token is kept in the browser's local storage. This is simple and fits a local demo; a public site should use an HTTP-only cookie.

## Built on

React, React Router, Vite, Lucide icons, and the Newsreader and Instrument Sans fonts (all open source, bundled locally: no outside request
when the site runs). The charts are our own SVG and CSS.

## Checks

The site was driven in Microsoft Edge with Playwright: reader and administrator pages on desktop, reader pages also at phone width, without
sideways scrolling or script errors. One complete reader journey was checked (register, required subjects, save, like, watchlist, ten
recommendations that exclude these papers, dismiss and undo, change the background, log out, log in), and that a reader cannot reach the
administrator pages. These browser checks were run by hand and are not part of `pytest`.
It was not tested in Firefox or Safari, nor with real users.
