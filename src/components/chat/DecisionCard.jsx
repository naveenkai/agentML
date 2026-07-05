/**
 * DecisionCard — renders a <decision importance="high|normal"> tag.
 *
 * Agents emit these to flag a notable choice (e.g. "treating X as
 * categorical because cardinality is 8"). importance="high" gets a
 * "KEY DECISION" label and brighter styling.
 */
import React from "react";
import { Lightbulb } from "lucide-react";

export default function DecisionCard({ content, importance = "normal" }) {
  const isHigh = importance === "high";

  return (
    <div
      className={`my-2 rounded-lg border-l-2 px-4 py-3 ${
        isHigh
          ? "border-l-gray-400 bg-gray-800/30"
          : "border-l-gray-600 bg-gray-800/20"
      }`}
    >
      <div className="flex items-start gap-2.5">
        <div className="flex-shrink-0 mt-0.5">
          <Lightbulb className={`w-4 h-4 ${isHigh ? "text-gray-400" : "text-gray-500"}`} />
        </div>
        <div className="flex-1 min-w-0">
          {isHigh && (
            <span className="text-[10px] font-medium uppercase tracking-wider text-gray-500 mb-1 block">
              Key Decision
            </span>
          )}
          <p
            className={`text-sm leading-relaxed ${
              isHigh ? "text-gray-200" : "text-gray-300"
            }`}
          >
            {content}
          </p>
        </div>
      </div>
    </div>
  );
}
