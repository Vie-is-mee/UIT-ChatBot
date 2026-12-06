import { useState, useCallback } from 'react';
import { createServerSession, deleteServerSession } from '../api';
import { ChatModeContext } from './chatModeCtx';

// Server-issued session credentials kept strictly in React memory (never localStorage)
const freshState = (defaultYear) => ({
  messages: [],
  sessionId: null,
  ownerToken: null,
  revision: 0,
  focusYear: defaultYear,
});

export const ChatModeProvider = ({ children }) => {
  const [mode, setMode] = useState('uit');
  const [isLoading, setIsLoading] = useState(false);
  const [pendingQuery, setPendingQuery] = useState(null);

  const [uitState, setUitState] = useState(() => freshState('2006'));
  const [cnpmState, setCnpmState] = useState(() => freshState('2008'));

  const currentState = mode === 'uit' ? uitState : cnpmState;
  const setCurrentState = useCallback(
    (updater) => (mode === 'uit' ? setUitState : setCnpmState)(updater),
    [mode]
  );

  const ensureSession = useCallback(async () => {
    if (currentState.sessionId && currentState.ownerToken) {
      return {
        sessionId: currentState.sessionId,
        ownerToken: currentState.ownerToken,
        revision: currentState.revision,
      };
    }
    try {
      const created = await createServerSession();
      setCurrentState((prev) => ({
        ...prev,
        sessionId: created.session_id,
        ownerToken: created.owner_token,
        revision: created.revision ?? 0,
      }));
      return {
        sessionId: created.session_id,
        ownerToken: created.owner_token,
        revision: created.revision ?? 0,
      };
    } catch {
      // Fallback to stateless public chat if session creation fails
      return { sessionId: null, ownerToken: null, revision: null };
    }
  }, [currentState.sessionId, currentState.ownerToken, currentState.revision, setCurrentState]);

  const updateRevision = useCallback((nextRev) => {
    if (typeof nextRev !== 'number') return;
    setCurrentState((prev) => ({ ...prev, revision: nextRev }));
  }, [setCurrentState]);

  const addMessage = useCallback((msg) => {
    setCurrentState((prev) => ({ ...prev, messages: [...prev.messages, msg] }));
  }, [setCurrentState]);

  const setFocusYear = useCallback((year) => {
    setCurrentState((prev) => ({ ...prev, focusYear: year }));
  }, [setCurrentState]);

  const askQuery = useCallback((q) => {
    if (!q) return;
    setPendingQuery({ q, ts: Date.now() });
  }, []);
  const consumePendingQuery = useCallback(() => setPendingQuery(null), []);

  const switchMode = useCallback((newMode) => {
    if (newMode === mode) return;
    setMode(newMode);
    setIsLoading(false);
  }, [mode]);

  // Branch clean server session on message edit (never drift client/server history)
  const editFromMessage = useCallback((index) => {
    const oldSid = currentState.sessionId;
    const oldTok = currentState.ownerToken;
    if (oldSid && oldTok) {
      deleteServerSession(oldSid, oldTok).catch(() => {});
    }
    setCurrentState((prev) => ({
      ...prev,
      messages: prev.messages.slice(0, index),
      sessionId: null,
      ownerToken: null,
      revision: 0,
    }));
  }, [currentState.sessionId, currentState.ownerToken, setCurrentState]);

  const startNewSession = useCallback(async () => {
    const oldSid = currentState.sessionId;
    const oldTok = currentState.ownerToken;
    if (oldSid && oldTok) {
      await deleteServerSession(oldSid, oldTok);
    }
    setCurrentState({
      messages: [],
      sessionId: null,
      ownerToken: null,
      revision: 0,
      focusYear: mode === 'uit' ? '2006' : '2008',
    });
    setIsLoading(false);
  }, [mode, currentState.sessionId, currentState.ownerToken, setCurrentState]);

  return (
    <ChatModeContext.Provider value={{
      mode,
      switchMode,
      messages: currentState.messages,
      sessionId: currentState.sessionId,
      ownerToken: currentState.ownerToken,
      revision: currentState.revision,
      focusYear: currentState.focusYear,
      ensureSession,
      updateRevision,
      addMessage,
      setFocusYear,
      isLoading,
      setIsLoading,
      startNewSession,
      editFromMessage,
      pendingQuery,
      askQuery,
      consumePendingQuery,
    }}>
      {children}
    </ChatModeContext.Provider>
  );
};
