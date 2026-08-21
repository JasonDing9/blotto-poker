/**
 * Static "About" page. Mounted at `/about` and linked from the lobby footer.
 * Short personal note on where the game came from and the bot project.
 */

let aboutStylesInjected = false;

export function renderAboutPage(app: HTMLElement): void {
  injectAboutStyles();
  app.innerHTML = '';

  const wrap = document.createElement('div');
  wrap.className = 'about-wrap';

  const back = document.createElement('a');
  back.href = '/';
  back.className = 'about-back';
  back.textContent = '← Back to lobby';

  const card = document.createElement('div');
  card.className = 'about-card';
  card.innerHTML = `
    <div class="about-tagline">About</div>
    <h1 class="about-heading">Blotto Poker</h1>

    <p>
      Blotto Poker is a game a few of us interns played and tinkered with for
      fun when I interned at Jane&nbsp;Street. It wasn't a work project or an
      interview puzzle, just something we did on breaks. I liked it enough to
      build this version so it's easy to play online with a friend.
    </p>
    <p>
      I also wanted to see whether I could train a model to play it well. That
      became <strong>AlphaBlotto</strong>, a bot taught entirely through
      self-play (an AlphaZero-style loop, with a value and policy network
      guiding a tree search). Part of the fun was seeing whether its sense of
      good play lined up with the instincts we'd picked up at the table.
      Sometimes it does, and sometimes it very much doesn't.
    </p>
    <p>
      It's a hobby project, still evolving. Play a friend, climb the ratings,
      or take on AlphaBlotto and see how your instincts hold up.
    </p>
    <p class="about-contact">
      Questions or found a bug? This is a hobby project I maintain in my spare
      time, so replies may be slow, but you can reach me at
      <a href="mailto:blottopoker@gmail.com">blottopoker@gmail.com</a>.
    </p>

    <div class="about-actions">
      <a href="/play/bot" class="about-action about-action--primary">Play AlphaBlotto</a>
      <a href="/rules" class="about-action">How to play</a>
    </div>
  `;

  wrap.appendChild(back);
  wrap.appendChild(card);
  app.appendChild(wrap);
}

function injectAboutStyles(): void {
  if (aboutStylesInjected) return;
  aboutStylesInjected = true;
  const style = document.createElement('style');
  style.id = 'blotto-about-styles';
  style.textContent = ABOUT_CSS;
  document.head.appendChild(style);
}

const ABOUT_CSS = `
.about-wrap {
  max-width: 640px;
  margin: 0 auto;
  padding: 24px 20px 64px;
  color: var(--text, #e8e6e3);
  font-family: 'DM Sans', system-ui, sans-serif;
}
.about-back {
  display: inline-block;
  margin-bottom: 16px;
  color: var(--text-dim, #8a9bb0);
  font-size: 13px;
  text-decoration: none;
  transition: color 0.15s;
}
.about-back:hover { color: var(--gold, #d4a74a); }
.about-card {
  background: linear-gradient(165deg, #131c34 0%, #0d1426 100%);
  border: 1px solid var(--border-mid, rgba(255,255,255,0.14));
  border-radius: 18px;
  padding: 40px 36px 32px;
  box-shadow: 0 24px 56px rgba(0,0,0,0.45), inset 0 1px 0 rgba(255,255,255,0.04);
}
.about-tagline {
  font-family: 'Playfair Display', serif;
  font-size: 13px;
  letter-spacing: 0.18em;
  text-transform: uppercase;
  color: var(--gold, #d4a74a);
  margin-bottom: 4px;
}
.about-heading {
  font-family: 'Playfair Display', serif;
  font-size: 30px;
  font-weight: 700;
  margin: 0 0 20px;
}
.about-card p {
  font-size: 15px;
  line-height: 1.65;
  color: var(--text, #e8e6e3);
  margin: 0 0 16px;
}
.about-card strong { color: var(--gold, #d4a74a); font-weight: 700; }
.about-contact {
  font-size: 13.5px !important;
  color: var(--text-dim, #8a9bb0) !important;
  border-top: 1px solid var(--border-subtle, rgba(255,255,255,0.08));
  padding-top: 16px;
}
.about-contact a { color: var(--gold, #d4a74a); text-decoration: none; }
.about-contact a:hover { text-decoration: underline; }
.about-actions {
  margin-top: 24px;
  display: flex;
  gap: 12px;
  flex-wrap: wrap;
}
.about-action {
  font-size: 14px;
  font-weight: 600;
  letter-spacing: 0.02em;
  padding: 10px 20px;
  border-radius: 999px;
  text-decoration: none;
  border: 1px solid var(--border-mid, rgba(255,255,255,0.14));
  color: var(--text, #e8e6e3);
  background: rgba(255,255,255,0.04);
  transition: background 0.15s, border-color 0.15s, filter 0.15s;
}
.about-action:hover { background: rgba(255,255,255,0.08); border-color: rgba(255,255,255,0.22); }
.about-action--primary {
  background: linear-gradient(140deg, #d4a74a 0%, #b88a2c 100%);
  color: #1a1208;
  border-color: rgba(212,167,74,0.6);
}
.about-action--primary:hover { filter: brightness(1.06); background: linear-gradient(140deg, #d4a74a 0%, #b88a2c 100%); }
`;
