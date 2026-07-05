/**
 * Tests for the WebSocket event handler + stop invariants.
 *
 * These encode behavior that previously lived only in comments:
 *  - streaming events accumulate into streamingParts; `done` finalizes them
 *  - after Stop, trailing agent-output events are dropped (no ghost message),
 *    but control events (error) still pass through
 */
import useChatStore from "./chatStore";

// Reset only the data fields (+ stub the network-touching loadSessions);
// setState shallow-merges, so the real actions (_handleWSEvent, stopAgent) stay.
function resetStore() {
  useChatStore.setState({
    messages: [],
    streamingParts: [],
    isStreaming: false,
    isLoading: false,
    _stopped: false,
    error: null,
    _ws: null, // sendWSMessage no-ops when there's no open socket
    loadSessions: () => {},
  });
}

const dispatch = (event) => useChatStore.getState()._handleWSEvent(event);
const state = () => useChatStore.getState();

beforeEach(resetStore);

describe("_handleWSEvent — streaming accumulation", () => {
  test("thinking and text events append to streamingParts", () => {
    dispatch({ type: "thinking", data: { content: "hmm" }, stage: "eda" });
    dispatch({ type: "text", data: { content: "hello" }, stage: "eda" });
    expect(state().streamingParts).toHaveLength(2);
    expect(state().streamingParts.map((p) => p.type)).toEqual(["thinking", "text"]);
  });

  test("done finalizes streamingParts into a single agent message", () => {
    useChatStore.setState({
      streamingParts: [{ type: "text", content: "answer" }],
      isStreaming: true,
    });
    dispatch({ type: "done", data: {} });
    expect(state().streamingParts).toHaveLength(0);
    expect(state().messages).toHaveLength(1);
    expect(state().messages[0].role).toBe("agent");
    expect(state().isStreaming).toBe(false);
  });
});

describe("stopAgent + _stopped guard", () => {
  test("stopAgent flushes the partial reply and sets _stopped", () => {
    useChatStore.setState({
      streamingParts: [{ type: "text", content: "partial" }],
      isStreaming: true,
    });
    state().stopAgent();
    expect(state()._stopped).toBe(true);
    expect(state().isStreaming).toBe(false);
    expect(state().streamingParts).toHaveLength(0);
    expect(state().messages).toHaveLength(1); // partial preserved
  });

  test("trailing content events after Stop are ignored (no repopulation)", () => {
    useChatStore.setState({ _stopped: true });
    dispatch({ type: "text", data: { content: "late" } });
    dispatch({ type: "thinking", data: { content: "late" } });
    expect(state().streamingParts).toHaveLength(0);
  });

  test("a trailing done after Stop does not append a ghost message", () => {
    useChatStore.setState({
      _stopped: true,
      streamingParts: [{ type: "text", content: "leftover" }],
    });
    dispatch({ type: "done", data: {} });
    expect(state().messages).toHaveLength(0);
  });

  test("control events (error) still pass through while stopped", () => {
    useChatStore.setState({ _stopped: true });
    dispatch({ type: "error", data: { message: "boom" } });
    expect(state().error).toBe("boom");
  });
});
