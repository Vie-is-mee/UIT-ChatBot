/**
 * Generation-guarded turn state tracker preventing stale SSE commits after Stop/Edit/NewChat (fixes F14).
 */
export class TurnTracker {
  constructor() {
    this._gen = 0;
    this._activeTurnId = null;
    this._controller = null;
    this._committedGens = new Set();
  }

  beginTurn(AbortControllerCtor = globalThis.AbortController) {
    this.invalidate('superseded');
    this._gen += 1;
    const gen = this._gen;
    const controller = AbortControllerCtor ? new AbortControllerCtor() : { signal: null, abort() {} };
    this._controller = controller;
    this._activeTurnId = null;
    return { gen, signal: controller.signal };
  }

  setTurnId(gen, turnId) {
    if (gen !== this._gen) return false;
    this._activeTurnId = turnId;
    return true;
  }

  isCurrent(gen) {
    return gen === this._gen;
  }

  canCommitTerminal(gen) {
    if (gen !== this._gen || this._committedGens.has(gen)) return false;
    this._committedGens.add(gen);
    return true;
  }

  invalidate() {
    const prevTurnId = this._activeTurnId;
    this._gen += 1;
    this._activeTurnId = null;
    if (this._controller) {
      try { this._controller.abort(); } catch { /* ignore */ }
      this._controller = null;
    }
    return prevTurnId;
  }

  get activeTurnId() {
    return this._activeTurnId;
  }
}
