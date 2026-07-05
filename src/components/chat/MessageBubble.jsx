/**
 * MessageBubble — renders one message (user, agent, or system).
 *
 * A message has `parts: [{ type, ... }]`. This component switches on
 * `part.type` and delegates to a specialized child component:
 *
 *   text            → ReactMarkdown
 *   thinking        → <ThinkingBlock>
 *   decision        → <DecisionCard>
 *   code            → <CodeBlock> (with stdout + plots + tables)
 *   hitl_request    → <HITLCard>
 *   data_preview    → <DataPreviewTable> (inline, on upload)
 *   stage_update    → simple inline divider
 *   debate_turn     → <DebateTurnPart> (group-chat style)
 *   debate_verdict  → <DebateVerdictPart>
 *
 * The `parts` array is produced by either:
 *   - the agent's streaming events (see chatStore._handleWSEvent), OR
 *   - the backend's saved message rows on session load
 */
import React from "react";
import { motion } from "framer-motion";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import { User, Bot, Info, ArrowRight, Gavel } from "lucide-react";
import CodeBlock from "./CodeBlock";
import ThinkingBlock from "./ThinkingBlock";
import DecisionCard from "./DecisionCard";
import HITLCard from "./HITLCard";

const STAGE_LABELS = {
  general: "General Analysis",
  eda: "Exploratory Data Analysis",
  preprocessing: "Preprocessing",
  feature_engineering: "Feature Engineering",
  modeling: "Model Training",
  modeling_a: "Model Training — Agent A (Trees)",
  modeling_b: "Model Training — Agent B (Linear)",
  debate: "Model Debate",
  evaluation: "Evaluation",
};

// ─── Debate Configs ─────────────────────────────────────────────────────────

const DEBATE_AGENTS = {
  a: {
    name: "Agent A",
    textClass: "text-blue-400",
    bubbleClass: "bg-blue-950/30 border-blue-500/15",
    avatarGradient: "from-blue-500 to-blue-700",
    iconPath: "M12 2L4 7v6c0 5.25 3.4 10.14 8 11.46 4.6-1.32 8-6.21 8-11.46V7l-8-5zm0 3l2.5 5H14v4h-4v-4H9.5L12 5z",
    align: "left",
  },
  b: {
    name: "Agent B",
    textClass: "text-orange-400",
    bubbleClass: "bg-orange-950/30 border-orange-500/15",
    avatarGradient: "from-orange-500 to-red-600",
    iconPath: "M3.5 18.5l6-6 4 4L22 8m0 0h-6m6 0v6",
    align: "right",
  },
  judge: {
    name: "Judge",
    textClass: "text-purple-400",
    bubbleClass: "bg-purple-950/30 border-purple-500/15",
    avatarGradient: "from-purple-500 to-violet-700",
    iconPath: "M12 3v18m-7-4l7-10 7 10M5 17h14",
    align: "left",
  },
};

function DebateAvatar({ agentId }) {
  const config = DEBATE_AGENTS[agentId];
  if (!config) return null;
  return (
    <div
      className={`w-7 h-7 rounded-full flex items-center justify-center flex-shrink-0 bg-gradient-to-br ${config.avatarGradient}`}
    >
      <svg
        viewBox="0 0 24 24"
        className="w-3.5 h-3.5 text-white"
        fill="none"
        stroke="currentColor"
        strokeWidth="2"
        strokeLinecap="round"
        strokeLinejoin="round"
      >
        <path d={config.iconPath} />
      </svg>
    </div>
  );
}

// ─── Markdown ───────────────────────────────────────────────────────────────

const mdComponents = {
  p: ({ children }) => <p className="mb-2 last:mb-0">{children}</p>,
  strong: ({ children }) => (
    <strong className="text-white font-semibold">{children}</strong>
  ),
  code: ({ node, children, ...props }) => {
    const isInline = !node?.properties?.className;
    return isInline ? (
      <code className="bg-gray-800 text-blue-300 px-1 py-0.5 rounded text-xs font-mono">
        {children}
      </code>
    ) : (
      <code {...props}>{children}</code>
    );
  },
  ul: ({ children }) => (
    <ul className="list-disc list-inside mb-2 space-y-1">{children}</ul>
  ),
  ol: ({ children }) => (
    <ol className="list-decimal list-inside mb-2 space-y-1">{children}</ol>
  ),
  li: ({ children }) => <li className="text-gray-300">{children}</li>,
  // GitHub-flavored markdown tables (via remark-gfm) — render as a real table,
  // not raw pipes. Wrapped so wide tables scroll instead of breaking the layout.
  table: ({ children }) => (
    <div className="my-2 overflow-x-auto">
      <table className="min-w-full text-xs border-collapse">{children}</table>
    </div>
  ),
  thead: ({ children }) => <thead className="bg-gray-800/60">{children}</thead>,
  tbody: ({ children }) => <tbody>{children}</tbody>,
  tr: ({ children }) => (
    <tr className="border-b border-gray-700/50 last:border-0">{children}</tr>
  ),
  th: ({ children }) => (
    <th className="px-3 py-1.5 text-left font-semibold text-gray-200 whitespace-nowrap">
      {children}
    </th>
  ),
  td: ({ children }) => (
    <td className="px-3 py-1.5 text-gray-300 align-top">{children}</td>
  ),
};

// ─── Debate Turn (rendered as a part inside agent message) ──────────────────

function DebateTurnPart({ part }) {
  const config = DEBATE_AGENTS[part.agent] || DEBATE_AGENTS.a;
  const isRight = config.align === "right";

  return (
    <div className={`flex items-start gap-2.5 my-2 ${isRight ? "flex-row-reverse" : ""}`}>
      <DebateAvatar agentId={part.agent} />
      <div className={`max-w-[85%] ${isRight ? "text-right" : ""}`}>
        <span className={`text-[11px] font-semibold ${config.textClass}`}>
          {config.name}
        </span>
        <div
          className={`mt-0.5 rounded-2xl px-3.5 py-2.5 border text-sm leading-relaxed ${config.bubbleClass} ${
            isRight ? "rounded-tr-sm" : "rounded-tl-sm"
          }`}
        >
          <div className={`prose prose-invert prose-sm max-w-none text-gray-200 ${isRight ? "text-left" : ""}`}>
            <ReactMarkdown remarkPlugins={[remarkGfm]} components={mdComponents}>
              {part.content}
            </ReactMarkdown>
          </div>
        </div>
      </div>
    </div>
  );
}

// ─── Debate Verdict (rendered as a part inside agent message) ───────────────

function DebateVerdictPart({ part }) {
  const winnerConfig = DEBATE_AGENTS[part.winner] || DEBATE_AGENTS.a;

  return (
    <div className="my-3">
      <div className={`rounded-xl border ${winnerConfig.bubbleClass} overflow-hidden`}>
        <div className={`flex items-center gap-2.5 px-4 py-2 bg-gradient-to-r ${winnerConfig.avatarGradient}`}>
          <Gavel className="w-4 h-4 text-white/90" />
          <span className="text-sm font-semibold text-white">
            {winnerConfig.name} Wins
          </span>
          {part.model_name && (
            <span className="text-xs text-white/60 ml-auto">{part.model_name}</span>
          )}
        </div>
        <div className="px-4 py-2.5">
          <div className="prose prose-invert prose-sm max-w-none text-gray-300 leading-relaxed">
            <ReactMarkdown remarkPlugins={[remarkGfm]} components={mdComponents}>
              {part.content || ""}
            </ReactMarkdown>
          </div>
        </div>
      </div>
    </div>
  );
}

// ─── Round Divider (between debate parts) ───────────────────────────────────

function DebateRoundDivider({ title }) {
  return (
    <div className="flex items-center gap-3 my-2">
      <div className="flex-1 h-px bg-gray-700/40" />
      <span className="text-[10px] font-medium text-gray-500 uppercase tracking-wider">
        {title}
      </span>
      <div className="flex-1 h-px bg-gray-700/40" />
    </div>
  );
}

// ─── Data Preview Table (shown on file upload) ──────────────────────────────

function DataPreviewTable({ part }) {
  const { columns, rows, var_name } = part;
  if (!rows || rows.length === 0) return null;

  const colNames = columns?.length > 0
    ? columns.map((c) => c.name)
    : Object.keys(rows[0] || {});

  // Show max 8 columns, hint at more
  const maxCols = 8;
  const visibleCols = colNames.slice(0, maxCols);
  const hiddenCount = colNames.length - visibleCols.length;

  return (
    <div className="mt-2 mb-1 rounded-lg border border-gray-700 overflow-hidden">
      <div className="overflow-x-auto">
        <table className="w-full text-xs">
          <thead>
            <tr className="bg-gray-800/80">
              {visibleCols.map((col) => (
                <th
                  key={col}
                  className="px-3 py-1.5 text-left font-semibold text-gray-400 border-b border-gray-700 whitespace-nowrap"
                >
                  {col}
                </th>
              ))}
              {hiddenCount > 0 && (
                <th className="px-3 py-1.5 text-left font-normal text-gray-600 border-b border-gray-700 whitespace-nowrap italic">
                  +{hiddenCount} more
                </th>
              )}
            </tr>
          </thead>
          <tbody>
            {rows.map((row, i) => (
              <tr key={i} className={i % 2 === 0 ? "bg-gray-900/40" : "bg-gray-800/20"}>
                {visibleCols.map((col) => (
                  <td
                    key={col}
                    className="px-3 py-1 text-gray-300 border-b border-gray-800/50 whitespace-nowrap max-w-[180px] truncate"
                  >
                    {row[col] === null || row[col] === undefined ? (
                      <span className="text-gray-600 italic">null</span>
                    ) : (
                      String(row[col])
                    )}
                  </td>
                ))}
                {hiddenCount > 0 && (
                  <td className="px-3 py-1 border-b border-gray-800/50 text-gray-600">…</td>
                )}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <div className="px-3 py-1 bg-gray-800/50 text-[10px] text-gray-500">
        Showing first {rows.length} rows of <code className="text-gray-400">{var_name}</code>
      </div>
    </div>
  );
}

// ─── Main Component ─────────────────────────────────────────────────────────

export default function MessageBubble({ message, isStreaming = false }) {
  const { role, parts } = message;

  const isUser = role === "user";
  const isSystem = role === "system";

  return (
    <motion.div
      initial={{ opacity: 0 }}
      animate={{ opacity: 1 }}
      transition={{ duration: 0.15 }}
      className={`flex items-start gap-3 px-4 py-3 ${
        isUser ? "flex-row-reverse" : ""
      }`}
    >
      {/* Avatar */}
      <div
        className={`w-8 h-8 rounded-full flex items-center justify-center flex-shrink-0 ${
          isUser
            ? "bg-gray-600"
            : isSystem
            ? "bg-gray-700"
            : "bg-gray-700"
        }`}
      >
        {isUser ? (
          <User className="w-4 h-4 text-gray-300" />
        ) : isSystem ? (
          <Info className="w-4 h-4 text-gray-400" />
        ) : (
          <Bot className="w-4 h-4 text-gray-300" />
        )}
      </div>

      {/* Content */}
      <div className={`flex-1 min-w-0 ${isUser ? "text-right" : ""}`}>
        {parts.map((part, idx) => {
          const key = `${message.id}-${idx}`;

          // ─── Text ───
          if (part.type === "text") {
            return (
              <div
                key={key}
                className={`rounded-2xl px-4 py-2 text-sm leading-relaxed ${
                  isUser
                    ? "inline-block bg-blue-600 text-white rounded-tr-sm"
                    : isSystem
                    ? "inline-block bg-gray-800 text-gray-300 border border-gray-700 rounded-tl-sm"
                    : "text-gray-200"
                }`}
              >
                <div className="prose prose-invert prose-sm max-w-none text-left [word-spacing:normal]">
                  <ReactMarkdown remarkPlugins={[remarkGfm]} components={mdComponents}>
                    {part.content}
                  </ReactMarkdown>
                </div>
              </div>
            );
          }

          // ─── Thinking ───
          if (part.type === "thinking") {
            return (
              <ThinkingBlock
                key={key}
                content={part.content}
                isStreaming={isStreaming && idx === parts.length - 1}
              />
            );
          }

          // ─── Decision ───
          if (part.type === "decision") {
            return (
              <DecisionCard
                key={key}
                content={part.content}
                importance={part.importance}
              />
            );
          }

          // ─── Code ───
          if (part.type === "code") {
            return (
              <CodeBlock
                key={key}
                code={part.code}
                result={part.result}
                description={part.description || ""}
              />
            );
          }

          // ─── HITL Request ───
          if (part.type === "hitl_request") {
            return (
              <HITLCard
                key={key}
                question={part.question}
                options={part.options}
                context={part.context}
                // Only interactive while it's the live streaming reply; a card
                // re-rendered from finalized history has no waiting backend.
                live={isStreaming}
              />
            );
          }

          // ─── Data Preview (table on upload) ───
          if (part.type === "data_preview") {
            return <DataPreviewTable key={key} part={part} />;
          }

          // ─── Stage Update ───
          if (part.type === "stage_update") {
            return (
              <div key={key} className="flex items-center gap-2 my-2 py-1">
                <ArrowRight className="w-3 h-3 text-gray-500" />
                <span className="text-xs font-medium text-gray-400 uppercase tracking-wider">
                  {STAGE_LABELS[part.stage] || part.stage}
                </span>
              </div>
            );
          }

          // ─── Debate Turn (inline group-chat style) ───
          if (part.type === "debate_turn") {
            // Check if round changed — insert divider
            const prevPart = idx > 0 ? parts[idx - 1] : null;
            const showDivider = part.round &&
              (!prevPart || prevPart.type !== "debate_turn" || prevPart.round !== part.round);

            return (
              <React.Fragment key={key}>
                {showDivider && (
                  <DebateRoundDivider title={part.round_title || `Round ${part.round}`} />
                )}
                <DebateTurnPart part={part} />
              </React.Fragment>
            );
          }

          // ─── Debate Verdict ───
          if (part.type === "debate_verdict") {
            return <DebateVerdictPart key={key} part={part} />;
          }

          return null;
        })}
      </div>
    </motion.div>
  );
}
