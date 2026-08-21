# Blotto Poker: Rules

Five towers. One deck. Two players racing to build better poker hands faster
than their opponent. Win the right combination of towers and the match is
yours.

> This file is the canonical text version of the in-app rules page
> (`ui/rules.ts`, rendered at `/rules`). Keep both in sync. The page shows a
> shared **Basics** section plus one of two self-contained variant rulesets,
> selected by a Classic / Category Registry toggle; this file mirrors that
> shape.

---

# Basics (both variants)

The board, the hand ranking, and the win conditions are identical in both
variants. Everything else differs, and is covered per variant below.

## The board

The board has **five towers**, each with two sides, one for each player.
Every side holds up to **five cards**, dealt one at a time. Think of every
tower as its own mini poker hand.

## Poker hand ranking (best to worst)

1. **Royal flush**: A-K-Q-J-10, same suit; the best hand
2. **Straight flush**: five in sequence, same suit
3. **Four of a kind**: four cards of the same rank
4. **Full house**: three of a kind plus a pair
5. **Flush**: five of the same suit
6. **Straight**: five in sequence, mixed suits
7. **Three of a kind**
8. **Two pair**
9. **One pair**
10. **High card**: none of the above; highest card wins

## How you win

The match ends the instant either of these happens:

- You hold **two adjacent towers**: 1+2, 2+3, 3+4, or 4+5.
- You hold all three **odd towers (1, 3, and 5)**.

These are checked after every move, so you can win mid-game without filling
every tower. You also win immediately if your opponent runs out of time (in
timed matches), resigns, or disconnects and doesn't return (once the
adjudication timer expires; see the *Claim victory* prompt). What happens if
the deck runs out with no winner depends on the variant, covered below.

---

# Classic

## Your turn

You start with a hand of **5 cards**. A turn has two phases, in order:

1. **Play.** Drop one card from your hand onto one of your five tower sides.
   Not onto a full side (five cards), and not onto a claimed tower.
2. **Draw.** Refill your hand with one card, from the blind face-down deck or
   by taking the visible face-up card (which flips a new one up).

Drawing from the deck is blind; taking the face-up is **fully public**: your
opponent learns its exact rank and suit, the same as cards you reveal to
prove a claim. Claiming a tower is a **free side-action** in Classic, you can
play a card and claim on the same turn.

## Claiming towers

A tower locks in your colour two ways:

1. **Early claim.** When your side forms a hand your opponent *can't beat* no
   matter what they draw next, the **Claim** button lights up. The engine
   checks every card still unseen, not just the deck; sometimes you'll reveal
   a few of your own held cards to prove it (that removes them from what your
   opponent could still draw), and the game tells you which.
   A side needs **at least 3 cards committed** before a claim is considered.
2. **Showdown.** If both sides fill all five slots with no early claim, the
   tower **auto-resolves**: the better five-card hand wins. An exact tie goes
   to whoever completed their side first. No tower is left in limbo at 5v5.

## Mulligan

Before the first card, both players get one blind, simultaneous
**starting-hand mulligan**: each decides whether to reshuffle and redraw
before either choice is revealed, so neither sees the other's cards first.
That is the only mulligan in Classic, there are no mid-game mulligans.

## The face-up card

Classic keeps a **single face-up card** beside the deck, with no timer. It
only changes when a player takes it, and the deck flips a new one into its
place.

## If the deck runs out

If nobody has met a win condition by the time neither player can move (no card
left to play and no tower to claim, which usually means the deck is empty),
every unclaimed full tower is awarded to the better five-card hand (an exact tie there goes to
whoever completed their side first). Then whoever holds **more towers** wins.
If both hold the same number of towers, the match is a **draw**.

---

# Category Registry

## Your turn

You start with a hand of **4 cards**. On your turn you may first take an
optional **mulligan** (see below), then do one of:

1. **Play** one card onto a tower side, or
2. **Claim** a tower, which *replaces* your play for the turn.

Either way you then **draw**, from the blind deck or the face-up pool.
Because a claim replaces your play but you still draw, a claim turn nets your
hand **+1 card** versus a normal play turn.

Drawing from the deck is blind; taking a face-up card is **fully public**:
your opponent learns its exact rank and suit, the same as cards revealed to
prove a claim.

## The registry & burning categories

Each player has an 8-slot **registry** of poker categories (Straight Flush
down to One Pair). Claiming a tower *burns* the hand's face-value category.
Royal Flush isn't a separate slot, a Royal burns the Straight Flush slot,
exactly as poker treats Royal as the highest straight flush. High Card is the
unbounded floor; you can claim with high card any number of times.

On a **repeat** claim of a burned category, the hand *downranks* for the lock
check:

- Straight Flush → Flush → High Card *(Royals burn here too)*
- Four of a Kind → Three of a Kind → One Pair → High Card
- Full House → Three of a Kind → One Pair → High Card
- Flush → High Card
- Straight → High Card
- Three of a Kind → One Pair → High Card
- Two Pair → One Pair → High Card
- One Pair → High Card

Your opponent's registry constrains *their* best-case completion in your lock
check the same way, so mid-tier hands like Two Pair and Three of a Kind
become genuinely lockable once both registries have burned through their high
categories. When you claim, the system **auto-picks the cheapest burning
interpretation** that still locks (e.g. claiming a full house as Three of a
Kind if that's enough to win); you can override in the dialog to burn a
higher category deliberately.

## Claiming towers

As in Classic, you claim early when your side forms a hand your opponent
*can't beat*, and the engine proves it against every reachable card
(registry-aware: the opponent's burned categories cap their best case too). A
side usually needs at least **3 cards** before a claim is possible. Very late,
when few cards remain unseen, the engine can also confirm rarer locks from
smaller sides.

Unlike Classic, 5v5 towers **do not auto-resolve**, each claim is a
deliberate move. If both sides hit 5 cards with exactly equal scores, either
side may claim it; in practice the **first-completer gets the first chance**
(the second-completer used their play to fill it and can't claim the same
turn). A burned category is committed the moment you click Claim, so your
opponent gets the in-between turns to react, burn matching categories, or
sneak claims of their own.

## Mulligans

A free pre-game **starting-hand mulligan** (simultaneous and blind, as in
Classic) *plus* **two mid-game mulligans** per player. A mid-game mulligan is
a setup step at the start of your turn: it shuffles your hand back into the
deck and redeals up to 4 cards, and you still owe a play or claim that turn.
At most one mulligan per turn, and only during the play phase, never after
you've drawn.

## The face-up pool

Instead of one face-up card, Registry has a **3-slot pool**. Each slot
expires after **5 turn-ends** (timers tick at the end of every player's turn,
not just yours); the expired card is shuffled back into the deck and the slot
refills from the top. A slot just drawn out gets a brand-new card with a
fresh full timer. Mulligans never touch the pool, only your own hand is
reshuffled.

## If the deck runs out

Once neither player can move (no card to play and no tower to claim, usually
because the deck is empty), if nobody has met a win condition the match falls
back to a **tower-points** tiebreaker:

- Each claimed tower scores 1 point for its owner.
- For an unclaimed tower, a side that has filled all five cards scores 1
  point. If *both* sides are full, the better five-card hand takes the point
  and an exact tie scores nothing for either. If only *one* side is full,
  that side takes the point outright.
- Towers where neither side is full score nothing.

Highest total wins; equal totals are a **draw**.
