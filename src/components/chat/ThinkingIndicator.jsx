/**
 * ThinkingIndicator — animated three-dot indicator.
 *
 * Shown between the user's message and the first streaming event from
 * the agent. Reads `currentStage` from the store to display a
 * stage-specific message (e.g. "Cleaning & preparing data…",
 * "Agent A is training tree-based models…").
 */
import React from "react";
import { motion } from "framer-motion";
import { Bot } from "lucide-react";
import useChatStore from "../../store/chatStore";

const STAGE_MESSAGES = {
  idle: "Thinking...",
  eda: "Exploring your data...",
  preprocessing: "Cleaning & preparing data...",
  feature_engineering: "Engineering features...",
  modeling: "Training models...",
  modeling_a: "Agent A is training tree-based models...",
  modeling_b: "Agent B is training linear models...",
  debate: "Comparing models...",
  evaluation: "Evaluating results...",
};

export default function ThinkingIndicator() {
  const currentStage = useChatStore((s) => s.currentStage);
  const message = STAGE_MESSAGES[currentStage] || "Thinking...";

  return (
    <motion.div
      initial={{ opacity: 0 }}
      animate={{ opacity: 1 }}
      exit={{ opacity: 0 }}
      transition={{ duration: 0.2 }}
      className="flex items-start gap-3 px-4 py-3"
    >
      <div className="w-8 h-8 rounded-full bg-gray-700 flex items-center justify-center flex-shrink-0">
        <Bot className="w-4 h-4 text-gray-300" />
      </div>
      <div className="flex items-center gap-2 pt-1.5">
        <span className="text-sm text-gray-400">{message}</span>
      </div>
    </motion.div>
  );
}
