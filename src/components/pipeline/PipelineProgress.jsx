/**
 * PipelineProgress — 5-step horizontal progress indicator.
 *
 * Stages: Prep → EDA → Features → Training → Evaluation.
 * Hidden when currentStage is `idle` (no pipeline in flight).
 *
 * `currentStage` is updated by the store whenever the backend emits
 * a `stage_update` event (see chatStore._handleWSEvent).
 */
import React from "react";
import { Check } from "lucide-react";

const STAGES = [
  { key: "preprocessing", label: "Prep" },
  { key: "eda", label: "EDA" },
  { key: "feature_engineering", label: "Features" },
  { key: "modeling", label: "Training" },
  { key: "evaluation", label: "Evaluation" },
];

function getStageIndex(stage) {
  return STAGES.findIndex((s) => s.key === stage);
}

export default function PipelineProgress({ currentStage }) {
  const activeIdx = getStageIndex(currentStage);

  if (activeIdx === -1 && currentStage !== "complete") return null;

  return (
    <div className="px-6 py-3 border-b border-gray-800/50 bg-gray-950">
      <div className="flex items-center justify-between max-w-2xl mx-auto">
        {STAGES.map((stage, idx) => {
          const isComplete =
            currentStage === "complete" || idx < activeIdx;
          const isActive = idx === activeIdx;

          return (
            <React.Fragment key={stage.key}>
              {/* Stage dot + label */}
              <div className="flex flex-col items-center gap-1.5">
                <div
                  className={`w-6 h-6 rounded-full flex items-center justify-center transition-colors ${
                    isComplete
                      ? "bg-emerald-500/20"
                      : isActive
                      ? "bg-blue-500/20"
                      : "bg-gray-800"
                  }`}
                >
                  {isComplete ? (
                    <Check className="w-3 h-3 text-emerald-400" />
                  ) : (
                    <div
                      className={`w-2 h-2 rounded-full ${
                        isActive ? "bg-blue-400" : "bg-gray-600"
                      }`}
                    />
                  )}
                </div>
                <span
                  className={`text-[10px] font-medium tracking-wide uppercase ${
                    isComplete
                      ? "text-emerald-400"
                      : isActive
                      ? "text-blue-400"
                      : "text-gray-600"
                  }`}
                >
                  {stage.label}
                </span>
              </div>

              {/* Connector line */}
              {idx < STAGES.length - 1 && (
                <div className="flex-1 h-px mx-2 mt-[-18px]">
                  <div
                    className={`h-full transition-colors ${
                      idx < activeIdx
                        ? "bg-emerald-500/40"
                        : "bg-gray-800"
                    }`}
                  />
                </div>
              )}
            </React.Fragment>
          );
        })}
      </div>
    </div>
  );
}
