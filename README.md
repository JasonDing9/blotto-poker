# Blotto Poker

Blotto Poker is a two-player card game played across five towers. Each tower is its own five-card poker hand, and you win the moment you control any two adjacent towers, or all three odd towers (1, 3, and 5). Play a friend, climb the ratings, or take on AlphaBlotto, a bot trained from scratch by self-play.

Full rules: [RULES.md](RULES.md). How the bot was trained: [TRAINING.md](TRAINING.md).

## Features

- **Two rule variants:** Classic, and Category Registry (a twist where claiming a tower burns a poker category from a personal registry). Both are covered in [RULES.md](RULES.md).
- **Three ways to play:** pass-and-play on one device, online against a friend via a shareable match code, and solo against AlphaBlotto.
- **Accounts and competition:** Google sign-in, per-variant Glicko-2 ratings, match history with replays, and a per-variant leaderboard. Guests can play unrated without an account.
- **A lobby** with quick-pair time controls and custom matches.

## AlphaBlotto

AlphaBlotto is an AlphaZero-style bot: a small neural network guides an information-set Monte Carlo tree search, and it was trained entirely by self-play, with no human game records. It runs in your browser via ONNX, so bot games cost the host nothing. The full account of how it was trained, including the experiments that failed or tied, is in [TRAINING.md](TRAINING.md).

## Tech

- **Client:** TypeScript single-page app (Vite).
- **Server:** Node with `ws` (run via `tsx`), server-authoritative for online play and clocks.
- **Storage:** SQLite (`better-sqlite3`, WAL) with forward-only migrations.
- **Auth:** Google OAuth with a session cookie; no passwords.
- **Engine:** a pure, isomorphic game engine in `game/` (no DOM, no I/O) shared by the client, the server, the tests, and the bot.
- **Deployment:** Docker on Fly.io, with the SQLite database on a persistent volume.

## Quick start

Requires Node 20+ and npm.

```bash
npm install
touch .env.local          # required; can stay empty (see below)
npm run dev               # client + match server together, http://localhost:5173
```

A `.env.local` file must exist because the dev server loads it. It can be **empty** for pass-and-play and bot games; to enable Google sign-in, add `GOOGLE_CLIENT_ID` and `GOOGLE_CLIENT_SECRET`. In development the Vite client proxies `/api` and `/ws` to the match server on `localhost:8787`, so everything lives on one origin.

Useful scripts:

| Command | Description |
| --- | --- |
| `npm run dev` | Client + match server together |
| `npm run dev:client` | Just the Vite client (pass-and-play and bot games work) |
| `npm run dev:server` | Just the match server |
| `npm run typecheck` | `tsc --noEmit` over the repo |
| `npm run build` | Type-check + production build to `dist/` |
| `npm run preview` | Serve the production build locally |
| `npm test` | Run the test suite (Vitest) |

There are also `bot:selfplay`, `bot:tournament`, and `bot:datagen` scripts for the self-play and evaluation pipeline; see [TRAINING.md](TRAINING.md) for context.

## Project layout

```
blotto/
├── main.ts            Entry point and router (lobby vs game)
├── game/              Pure, isomorphic engine: rules, hand eval, variants, tower claims
├── protocol/          Wire types shared by client and server, plus state redaction
├── modes/             The GameMode seam: local (pass-and-play), bot, and online
├── ui/                DOM rendering, animations, and pages (profile, settings, leaderboard, rules, about)
├── lobby/             Lobby and bot-setup pages
├── server/            Node/ws match server, Google OAuth, SQLite (db, users, matches, leaderboard), migrations
├── bot/               AlphaBlotto: information-set MCTS/PIMC search plus neural-net evaluation
├── public/models/     Trained model weights served to the client
├── RULES.md           Full ruleset for both variants
└── TRAINING.md        How AlphaBlotto was trained
```

## Architecture note

The UI never touches the engine directly; it talks to a `GameMode` (local, bot, or online) that exposes one snapshot-and-commit interface. Online play is server-authoritative: the client forwards its intent and then applies the server's filtered broadcast, which redacts the opponent's hidden cards until the game ends. That is why the same rendering code drives pass-and-play, bot games, and online matches without knowing which is which.
