/**
 * ThinkingBlock — collapsible <thinking>...</thinking> content.
 *
 * Auto-expanded while the agent is actively streaming (so the user
 * can watch the reasoning), collapsed once finalized to keep the
 * conversation skimmable.
 */
import React, { useState } from "react";
import { motion, AnimatePresence } from "framer-motion";
import { ChevronDown, Brain } from "lucide-react";

export default function ThinkingBlock({ content, isStreaming = false }) {
  const [isExpanded, setIsExpanded] = useState(isStreaming);

  return (
    <div className="my-2">
      {/* Toggle */}
      <button
        onClick={() => setIsExpanded(!isExpanded)}
        className="flex items-center gap-2 px-3 py-1.5 rounded-full bg-gray-800/60 border border-gray-700/50 hover:border-gray-600/50 transition-colors group"
      >
        <Brain className="w-3.5 h-3.5 text-gray-400 group-hover:text-gray-300 transition-colors" />
        <span className="text-xs text-gray-400 group-hover:text-gray-300 transition-colors">
          {isStreaming ? "Thinking..." : "Reasoning"}
        </span>
        <motion.div
          animate={{ rotate: isExpanded ? 180 : 0 }}
          transition={{ duration: 0.15 }}
        >
          <ChevronDown className="w-3 h-3 text-gray-500" />
        </motion.div>
      </button>

      {/* Expanded content */}
      <AnimatePresence>
        {isExpanded && (
          <motion.div
            initial={{ height: 0, opacity: 0 }}
            animate={{ height: "auto", opacity: 1 }}
            exit={{ height: 0, opacity: 0 }}
            transition={{ duration: 0.2, ease: [0.4, 0, 0.2, 1] }}
            className="overflow-hidden"
          >
            <div className="mt-2 pl-4 border-l border-gray-700/50">
              <p className="text-sm text-gray-400 leading-relaxed">
                {content}
              </p>
            </div>
          </motion.div>
        )}
      </AnimatePresence>
    </div>
  );
}
