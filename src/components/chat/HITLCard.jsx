/**
 * HITLCard — renders a Human-in-the-Loop approval prompt.
 *
 * Shown when the backend emits an `hitl_request` event (currently rare
 * in unified mode but the plumbing remains). The user picks an option;
 * non-`modify` options resolve immediately, `modify` opens a textarea
 * for free-form feedback. Submission calls store.sendHITLResponse
 * which sends `{type:"hitl_response", response:{action,text}}` over
 * the WebSocket to unblock the paused agent.
 */
import React, { useState } from "react";
import { motion } from "framer-motion";
import { HelpCircle, Send } from "lucide-react";
import useChatStore from "../../store/chatStore";

export default function HITLCard({ question, options = [], context = "", live = true }) {
  const [selectedAction, setSelectedAction] = useState(null);
  const [modifyText, setModifyText] = useState("");
  const [showModifyInput, setShowModifyInput] = useState(false);
  const sendHITLResponse = useChatStore((s) => s.sendHITLResponse);

  const handleSelect = (option) => {
    if (!live) return; // stale card from history — the backend has no waiter
    if (option.value === "modify") {
      setShowModifyInput(true);
      setSelectedAction("modify");
      return;
    }
    setSelectedAction(option.value);
    sendHITLResponse(option.value);
  };

  const handleModifySubmit = () => {
    if (!modifyText.trim()) return; // Don't submit empty modifications
    sendHITLResponse("modify", modifyText.trim());
    setShowModifyInput(false);
  };

  const isResolved = selectedAction && !showModifyInput;
  // Interactive only while live AND not yet answered. A stale history card
  // (live=false) renders muted with no clickable options.
  const interactive = live && !isResolved;

  return (
    <motion.div
      initial={{ opacity: 0 }}
      animate={{ opacity: 1 }}
      transition={{ duration: 0.2 }}
      className={`my-3 rounded-xl border overflow-hidden ${
        interactive
          ? "border-blue-500/30 bg-gray-800/60"
          : "border-gray-700/50 bg-gray-800/30"
      }`}
    >
      {/* Top accent border for pending */}
      {interactive && (
        <div className="h-0.5 bg-blue-500/60" />
      )}

      <div className="p-4">
        {/* Question */}
        <div className="flex items-start gap-2.5 mb-3">
          <HelpCircle
            className={`w-4 h-4 flex-shrink-0 mt-0.5 ${
              interactive ? "text-blue-400" : "text-gray-500"
            }`}
          />
          <p
            className={`text-sm leading-relaxed ${
              interactive ? "text-gray-200" : "text-gray-400"
            }`}
          >
            {question}
          </p>
        </div>

        {/* Context */}
        {context && (
          <div className="mb-3 ml-6.5 text-xs text-gray-500 bg-gray-900/50 rounded-lg p-2.5">
            {context}
          </div>
        )}

        {/* Stale card from history — no live backend waiter */}
        {!live && !isResolved && (
          <div className="ml-6.5 text-xs text-gray-500 italic">
            This request is no longer active.
          </div>
        )}

        {/* Options */}
        {interactive && (
          <div className="flex flex-wrap gap-2 ml-6.5">
            {options.map((option) => (
              <button
                key={option.value}
                onClick={() => handleSelect(option)}
                className={`px-3 py-1.5 text-xs font-medium rounded-lg transition-all ${
                  option.value === "approve"
                    ? "bg-emerald-500/10 text-emerald-400 border border-emerald-500/30 hover:bg-emerald-500/20"
                    : option.value === "reject"
                    ? "bg-red-500/10 text-red-400 border border-red-500/30 hover:bg-red-500/20"
                    : "bg-gray-700/50 text-gray-300 border border-gray-600/50 hover:bg-gray-700"
                }`}
              >
                {option.label}
              </button>
            ))}
          </div>
        )}

        {/* Modify input */}
        {showModifyInput && (
          <motion.div
            initial={{ height: 0, opacity: 0 }}
            animate={{ height: "auto", opacity: 1 }}
            className="mt-3 ml-6.5 flex gap-2"
          >
            <input
              type="text"
              value={modifyText}
              onChange={(e) => setModifyText(e.target.value)}
              onKeyDown={(e) => e.key === "Enter" && handleModifySubmit()}
              placeholder="Describe what you'd like to change..."
              className="flex-1 px-3 py-2 text-sm bg-gray-900 border border-gray-700 rounded-lg text-gray-200 placeholder-gray-500 focus:outline-none focus:border-blue-500/50"
              autoFocus
            />
            <button
              onClick={handleModifySubmit}
              className="p-2 text-blue-400 hover:text-blue-300 hover:bg-blue-500/10 rounded-lg transition-colors"
            >
              <Send className="w-4 h-4" />
            </button>
          </motion.div>
        )}

        {/* Resolved state */}
        {isResolved && (
          <div className="ml-6.5 text-xs text-gray-500">
            Responded: <span className="text-gray-400">{selectedAction}</span>
          </div>
        )}
      </div>
    </motion.div>
  );
}
