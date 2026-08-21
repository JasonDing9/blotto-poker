/**
 * Glicko-2 rating math. Pure functions; no DB, no time, no side effects.
 * Call `updateFromMatch` with both players' pre-match state + the outcome
 * seen by player A to get their updated state. Call it a second time with
 * the perspectives flipped for player B.
 *
 * Reference: Glickman, "Example of the Glicko-2 system" (2013):
 *   http://www.glicko.net/glicko/glicko2.pdf
 *
 * Parameter choices:
 *   - System constant τ = 0.5 (reasonable default; controls volatility drift)
 *   - Rating period = one match (good enough at small scale; batch later)
 *   - Internal scale factor q = 173.7178, from the paper
 */

export interface GlickoState {
  rating: number;
  rd: number;
  volatility: number;
}

/** Outcome from the perspective of the "self" player. */
export type GlickoScore = 0 | 0.5 | 1;

export const GLICKO_TAU = 0.5;
export const GLICKO_SCALE = 173.7178;
export const GLICKO_DEFAULT: GlickoState = {
  rating: 1500,
  rd: 350,
  volatility: 0.06,
};

/**
 * Update the "self" player's state after a single game against "opp".
 * Does not mutate either argument. `score` is 1 (win), 0.5 (draw), 0 (loss).
 */
export function updateFromMatch(
  self: GlickoState,
  opp: GlickoState,
  score: GlickoScore,
): GlickoState {
  // Step 2: convert to Glicko-2 scale.
  const mu = (self.rating - 1500) / GLICKO_SCALE;
  const phi = self.rd / GLICKO_SCALE;
  const sigma = self.volatility;

  const muJ = (opp.rating - 1500) / GLICKO_SCALE;
  const phiJ = opp.rd / GLICKO_SCALE;

  // Step 3: compute g(φ_j) and E(μ, μ_j, φ_j).
  const g = 1 / Math.sqrt(1 + (3 * phiJ * phiJ) / (Math.PI * Math.PI));
  const E = 1 / (1 + Math.exp(-g * (mu - muJ)));

  // Step 4: estimate variance v.
  const v = 1 / (g * g * E * (1 - E));

  // Step 5: estimated improvement Δ.
  const delta = v * g * (score - E);

  // Step 6: iterate to find new volatility σ'.
  const sigmaPrime = newVolatility(phi, v, delta, sigma);

  // Step 7: new pre-rating-period RD then new RD.
  const phiStar = Math.sqrt(phi * phi + sigmaPrime * sigmaPrime);
  const phiPrime = 1 / Math.sqrt(1 / (phiStar * phiStar) + 1 / v);

  // Step 8: new rating μ'.
  const muPrime = mu + phiPrime * phiPrime * g * (score - E);

  return {
    rating: muPrime * GLICKO_SCALE + 1500,
    rd: phiPrime * GLICKO_SCALE,
    volatility: sigmaPrime,
  };
}

/**
 * Forward-project the rating change `self` would see for each of the
 * three possible outcomes against `opp`, expressed as deltas (post minus
 * pre) on the integer-rounded rating. Used to show players an
 * "if-you-win / if-you-lose" preview at the start of a rated match.
 *
 * Both players' Glicko states are required because RD asymmetry skews
 * the magnitudes; a 1500 with RD=350 stands to gain or lose more than a
 * 1500 with RD=80 against the same opponent. The deltas returned here
 * are *not* commutative — flipping `self` and `opp` and asking for the
 * "win" delta gives the opponent's loss delta.
 */
export function projectRatingDeltas(
  self: GlickoState,
  opp: GlickoState,
): { win: number; loss: number; draw: number } {
  const round = (post: GlickoState) =>
    Math.round(post.rating) - Math.round(self.rating);
  return {
    win: round(updateFromMatch(self, opp, 1)),
    loss: round(updateFromMatch(self, opp, 0)),
    draw: round(updateFromMatch(self, opp, 0.5)),
  };
}

/**
 * Illinois-algorithm root-finder for the new volatility. The closed-form
 * update isn't available; Glickman specifies this as an iterative solve of
 * f(x) = 0 where x = ln(σ^2). Converges in ~5 iterations for sane inputs.
 */
function newVolatility(
  phi: number,
  v: number,
  delta: number,
  sigma: number,
): number {
  const tau = GLICKO_TAU;
  const a = Math.log(sigma * sigma);
  const epsilon = 1e-6;

  const f = (x: number): number => {
    const ex = Math.exp(x);
    const num1 = ex * (delta * delta - phi * phi - v - ex);
    const den1 = 2 * (phi * phi + v + ex) ** 2;
    const term2 = (x - a) / (tau * tau);
    return num1 / den1 - term2;
  };

  // Step 2 of the paper: bracket the root.
  let A = a;
  let B: number;
  if (delta * delta > phi * phi + v) {
    B = Math.log(delta * delta - phi * phi - v);
  } else {
    let k = 1;
    while (f(a - k * tau) < 0) k += 1;
    B = a - k * tau;
  }

  let fA = f(A);
  let fB = f(B);
  let iter = 0;
  while (Math.abs(B - A) > epsilon && iter < 100) {
    const C = A + ((A - B) * fA) / (fB - fA);
    const fC = f(C);
    if (fC * fB <= 0) {
      A = B;
      fA = fB;
    } else {
      fA /= 2;
    }
    B = C;
    fB = fC;
    iter += 1;
  }
  return Math.exp(A / 2);
}
