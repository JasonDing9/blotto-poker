import type { PlayerId, GameState, Card } from '../game/types.ts';
import type { Intent } from '../protocol/types.ts';
import type { INNBackend } from './nn-backend.ts';

export type BotDifficulty = 'easy' | 'medium' | 'hard' | 'expert';

export interface BotConfig {
  difficulty: BotDifficulty;
  /** How many random fills to use when estimating per-side win equity. */
  equitySamples: number;
  /** How many opponent-hand + deck samples to draw for PIMC. 0 disables PIMC
   *  and falls back to single-world heuristic scoring. */
  pimcSamples: number;
  /** Plies of opponent-response lookahead inside each PIMC rollout. 0 means
   *  "score the position immediately after my move." */
  lookaheadPlies: 0 | 1;
  /** Maximum number of cards the bot is willing to reveal during a claim. */
  maxClaimReveals: number;
  /** Add bonuses for moves that progress toward the cheaper of the two win
   *  conditions (adjacent-pair vs 1/3/5). */
  winPlanAware: boolean;
  /** Softmax temperature applied to the candidate-action scores. 0 means
   *  argmax (deterministic). Higher values produce occasional suboptimal
   *  choices, which is what the easy preset uses to feel more human. */
  moveTemperature: number;
  /** Information level the bot is allowed to use when sampling worlds /
   *  estimating opponent hands. */
  cardCounting: 'none' | 'played' | 'all';
  /** Whether ISMCTS determinizations should bias opponent-hand draws by
   *  the opponent's observed play-strength (`true`) or treat all unseen
   *  cards as equally likely (`false`). The biased sampler concentrates
   *  search budget on more probable worlds, which is a measurable
   *  win for medium / hard bots; easy stays unbiased so it feels less
   *  prescient. */
  informedSampling: boolean;
  /** Track per-action proven-win/proven-loss counters inside ISMCTS and
   *  bias selection (UCB) and the final root-action choice accordingly.
   *  This is the MCTS-Solver extension from Saffidine et al. (2012):
   *  proven losses are pruned from search, proven wins are preferred
   *  over high-mean unproven actions. Disabling it falls back to plain
   *  visit-count-based action selection. Default `true` for the
   *  user-facing presets; the tournament harness also uses this flag
   *  to A/B the upgrade. */
  useMctsSolver: boolean;
  /** Use PUCT (predictor + UCB) at the root, with priors derived from
   *  `scoreAllActions`. PUCT biases early visits toward heuristically
   *  promising moves so the search converges faster on the genuinely
   *  best action. Currently applied at the root only — non-root nodes
   *  stay on plain UCB1 because evaluating priors at every interior
   *  expansion would dominate the iteration budget. */
  usePuct: boolean;
  /** Enable the synergy / hand-followup / rank-prior / denial terms in
   *  the heuristic policy. These are deterministic add-ons that
   *  compensate for Monte Carlo noise (small-N samplers can't see e.g.
   *  "this card pairs with the one I already played here"). On by
   *  default for the user-facing presets; the tournament harness flips
   *  it off to A/B-test the heuristic upgrade against the prior
   *  evaluator. */
  enhancedHeuristic: boolean;
  /** Hard cap (ms) on per-decision compute. The bot bails early if it has
   *  already produced a candidate move and time is running out. */
  budgetMs: number;
  /** Minimum iterations before stopping, even if budgetMs is exceeded.
   *  Ensures quality under CPU contention. Defaults to 0 (no minimum). */
  minIterations?: number;
  /** Optional pre-loaded value+policy network, behind an async
   *  backend interface. Both the pure-TS forward pass and the
   *  onnxruntime-backed forward pass implement INNBackend, so MCTS
   *  doesn't need to know which one it's holding. Loading from
   *  disk/network is the orchestrator's job — keeping it on
   *  `BotConfig` lets a single instance be shared across many
   *  parallel sessions. */
  nn?: INNBackend;
  /** When `nn` is set, replace the heuristic-derived PUCT root prior
   *  with the NN policy head's predicted distribution. Falls back
   *  silently to the heuristic prior when `nn` is undefined. */
  useNnPolicy: boolean;
  /** When `nn` is set, blend the NN value head into the leaf evaluator
   *  used at rollout cutoff. 0 = pure heuristic (current behaviour);
   *  1 = pure NN; values in between linearly mix. Setting this to 1
   *  also lets us shorten rollouts (fewer plies before cutoff) since
   *  the NN value is a learned approximation of the long-horizon
   *  outcome. Falls back to pure heuristic when `nn` is undefined. */
  nnValueBlend: number;
  /** When `nn` is set AND this is true, the rollout uses the NN
   *  policy head to pick moves at each ply (sampled from the masked
   *  softmax) instead of the heuristic `scoreAllActions`. Combined
   *  with the ORT backend, this collapses per-ply cost from
   *  ~200-540 us (heuristic) to ~44 us (ORT), letting us keep
   *  rollouts on at much higher iteration counts than before. With
   *  the pure-TS backend the per-ply cost is comparable to the
   *  heuristic, so the flag is only worthwhile alongside ORT. */
  nnRolloutPolicy: boolean;
  /** Disable the rollout phase entirely — leaf gets evaluated
   *  immediately by the leaf evaluator (heuristic or NN). Used to
   *  isolate "does the rollout phase actually help?" in A/B tests
   *  against a baseline that keeps rollouts on. Off by default. */
  disableRollouts?: boolean;
}

export const PRESETS: Record<BotDifficulty, BotConfig> = {
  // Easy stays heuristic-only (fast, slightly noisy, doesn't card-count).
  // We deliberately don't run ISMCTS here: a beginner-feeling bot needs
  // to look like it doesn't see things, not like a strong bot rolling
  // dice on its second-favorite move.
  easy: {
    difficulty: 'easy',
    equitySamples: 12,
    pimcSamples: 0,
    lookaheadPlies: 0,
    maxClaimReveals: 0,
    winPlanAware: false,
    moveTemperature: 1.4,
    cardCounting: 'none',
    informedSampling: false,
    useMctsSolver: false,
    usePuct: false,
    enhancedHeuristic: true,
    budgetMs: 80,
    useNnPolicy: false,
    nnValueBlend: 0,
    nnRolloutPolicy: false,
  },
  // Medium and hard use ISMCTS with time-based budgets. The other knobs
  // still apply: they configure the rollout policy + leaf evaluator that
  // run inside each MCTS iteration.
  medium: {
    difficulty: 'medium',
    equitySamples: 16,
    pimcSamples: 0,
    lookaheadPlies: 0,
    maxClaimReveals: 1,
    winPlanAware: true,
    moveTemperature: 0,
    cardCounting: 'played',
    informedSampling: true,
    useMctsSolver: true,
    usePuct: true,
    enhancedHeuristic: true,
    budgetMs: 800,
    useNnPolicy: false,
    nnValueBlend: 0,
    nnRolloutPolicy: false,
  },
  hard: {
    difficulty: 'hard',
    equitySamples: 20,
    pimcSamples: 0,
    lookaheadPlies: 1,
    maxClaimReveals: 5,
    winPlanAware: true,
    moveTemperature: 0,
    cardCounting: 'all',
    informedSampling: true,
    useMctsSolver: true,
    usePuct: true,
    enhancedHeuristic: true,
    budgetMs: 2500,
    useNnPolicy: false,
    nnValueBlend: 0,
    nnRolloutPolicy: false,
  },
  expert: {
    difficulty: 'expert',
    equitySamples: 20,
    pimcSamples: 0,
    lookaheadPlies: 1,
    maxClaimReveals: 5,
    winPlanAware: true,
    moveTemperature: 0,
    cardCounting: 'all',
    informedSampling: true,
    useMctsSolver: true,
    usePuct: true,
    enhancedHeuristic: true,
    budgetMs: 10000,
    minIterations: 4000,
    useNnPolicy: true,
    nnValueBlend: 1.0,
    nnRolloutPolicy: true,
  },
};

/** A candidate action the bot could take this turn, scored by its decision
 *  procedure. The orchestrator turns the chosen `BotAction` into the same
 *  `Intent` value a human click would produce. */
export type BotAction =
  | { kind: 'play'; cardIndexInHand: number; laneId: number; card: Card }
  | { kind: 'draw'; source: 'deck' | 'faceUp'; slot?: number }
  | { kind: 'claim'; laneId: number }
  | { kind: 'mulligan' };

export interface ScoredAction {
  action: BotAction;
  score: number;
}

export interface BotDecision {
  action: BotAction;
  intent: Intent;
  /** Per-candidate scores for telemetry / debugging only — never read by the
   *  game engine. */
  considered: ScoredAction[];
  /** Wall-clock ms this decision took. */
  elapsedMs: number;
  /** ISMCTS iterations completed within the budget (0 for easy / heuristic).
   *  Useful for tracking how much search the bot actually got to do. */
  iterations: number;
  /** Effective budget actually used for this decision (after dynamic
   *  scaling). Useful for telemetry. */
  effectiveBudgetMs?: number;
}

/** Per-decision context passed by the orchestrator: clock state, increment,
 *  and any other situational signals that should influence how much time
 *  the bot is willing to spend on this single move. All fields are optional
 *  — when omitted, the bot uses its difficulty preset's static budget. */
export interface BotDecisionContext {
  /** Time on the bot's clock at the start of the decision (ms). */
  clockMs?: number;
  /** Per-turn increment (ms). */
  incrementMs?: number;
  /** Hard cap on this decision's budget in ms (overrides the dynamic
   *  formula's max if smaller). Used by self-play harnesses to keep
   *  tournament games to a predictable length. */
  hardCapMs?: number;
}

/** Public projection of the GameState the bot is allowed to look at. The
 *  bot is disciplined about ignoring fields it shouldn't see, but having a
 *  redacted view available makes it easy to assert (in tests / self-play)
 *  that the policy never touches hidden state. */
export interface PublicView {
  state: GameState;
  seat: PlayerId;
  opponent: PlayerId;
  /** Cards I'm certain are in the opponent's hand right now (face-up grabs
   *  they took, minus any of those they've since played to a tower). Empty
   *  unless `cardCounting` >= 'all'. */
  knownInOpponentHand: Card[];
  /** All cards that are *not* in my hand, on a tower, in discard, or face-up.
   *  i.e. the union of (opponent's hand ∪ deck) from my POV. */
  unseenPool: Card[];
  /** Number of cards opponent currently holds (always public — derivable
   *  from the move log + starting hand size). */
  opponentHandSize: number;
  /** Number of cards left in the deck (always public — derivable from move
   *  log + initial deal). */
  deckSize: number;
}
