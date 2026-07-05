/**
 * CodeBlock — one executed code cell + its result.
 *
 * Renders a collapsible card with:
 *   - Header: code description, success/fail icon, copy button, expand
 *   - Body (when expanded):
 *       * Python syntax-highlighted code (Prism / vscDarkPlus)
 *       * Output: stdout, tables (via <TableOutput>), plots (via
 *         <ChartOutput>), error (red)
 *
 * Auto-expanded when there's a plot to show or when isExecuting.
 *
 * Receives `code` + `result` directly from the agent stream:
 *   result = { success, stdout, stderr, error, plots: [b64], tables: [html] }
 */
import React, { useState } from "react";
import { motion, AnimatePresence } from "framer-motion";
import { Prism as SyntaxHighlighter } from "react-syntax-highlighter";
import { vscDarkPlus } from "react-syntax-highlighter/dist/esm/styles/prism";
import {
  Copy,
  Check,
  CheckCircle,
  XCircle,
  ChevronDown,
  Code2,
} from "lucide-react";
import ChartOutput from "./ChartOutput";
import TableOutput from "./TableOutput";

export default function CodeBlock({
  code,
  result,
  description = "",
  isExecuting = false,
}) {
  const hasPlots = result?.plots?.length > 0;
  const [isExpanded, setIsExpanded] = useState(hasPlots || isExecuting);
  const [copied, setCopied] = useState(false);

  const handleCopy = (e) => {
    e.stopPropagation();
    navigator.clipboard.writeText(code);
    setCopied(true);
    setTimeout(() => setCopied(false), 2000);
  };

  const success = result?.success !== false;
  const hasOutput =
    result &&
    (result.stdout ||
      result.error ||
      result.plots?.length > 0 ||
      result.tables?.length > 0);

  // Auto-generate description from first line of code if not provided
  const label =
    description ||
    (code
      ? code.split("\n")[0].slice(0, 60) +
        (code.split("\n")[0].length > 60 ? "..." : "")
      : "Code");

  return (
    <div className="my-2 rounded-lg border border-gray-700/60 overflow-hidden bg-gray-900/40">
      {/* Collapsed header — always visible */}
      <button
        onClick={() => setIsExpanded(!isExpanded)}
        className="w-full flex items-center gap-2.5 px-3 py-2 hover:bg-gray-800/40 transition-colors"
      >
        <Code2 className="w-3.5 h-3.5 text-gray-500 flex-shrink-0" />

        <span className="flex-1 text-left text-xs text-gray-400 truncate font-mono">
          {label}
        </span>

        {/* Status icon */}
        {result &&
          !isExecuting &&
          (success ? (
            <CheckCircle className="w-3.5 h-3.5 text-emerald-400 flex-shrink-0" />
          ) : (
            <XCircle className="w-3.5 h-3.5 text-red-400 flex-shrink-0" />
          ))}

        {/* Executing indicator */}
        {isExecuting && (
          <div className="w-2 h-2 rounded-full bg-blue-400" />
        )}

        {/* Copy button */}
        <div
          onClick={handleCopy}
          className="p-0.5 text-gray-500 hover:text-gray-300 transition-colors flex-shrink-0"
          title="Copy code"
        >
          {copied ? (
            <Check className="w-3 h-3" />
          ) : (
            <Copy className="w-3 h-3" />
          )}
        </div>

        {/* Expand chevron */}
        <motion.div
          animate={{ rotate: isExpanded ? 180 : 0 }}
          transition={{ duration: 0.2 }}
        >
          <ChevronDown className="w-3.5 h-3.5 text-gray-500 flex-shrink-0" />
        </motion.div>
      </button>

      {/* Expanded content */}
      <AnimatePresence>
        {isExpanded && (
          <motion.div
            initial={{ height: 0 }}
            animate={{ height: "auto" }}
            exit={{ height: 0 }}
            transition={{ duration: 0.25, ease: [0.4, 0, 0.2, 1] }}
            className="overflow-hidden"
          >
            {/* Code body */}
            <div className="text-sm border-t border-gray-700/40">
              <SyntaxHighlighter
                language="python"
                style={vscDarkPlus}
                customStyle={{
                  margin: 0,
                  padding: "12px 16px",
                  background: "rgba(30, 30, 46, 0.6)",
                  fontSize: "12px",
                }}
                wrapLines
                wrapLongLines
              >
                {code}
              </SyntaxHighlighter>
            </div>

            {/* Output section */}
            {hasOutput && (
              <div className="border-t border-gray-700/40 bg-gray-900/30">
                <div className="px-3 py-1 bg-gray-800/30 border-b border-gray-700/30">
                  <span className="text-[10px] font-medium text-gray-500 uppercase tracking-wider">
                    Output
                  </span>
                </div>
                <div className="p-3 space-y-2">
                  {result.stdout && (
                    <pre className="text-xs text-gray-300 whitespace-pre-wrap font-mono leading-relaxed">
                      {result.stdout}
                    </pre>
                  )}

                  {result.tables?.map((html, i) => (
                    <TableOutput key={i} html={html} />
                  ))}

                  {result.plots?.length > 0 && (
                    <div className="space-y-2">
                      {result.plots.map((b64, i) => (
                        <div key={i}>
                          <ChartOutput base64={b64} />
                        </div>
                      ))}
                    </div>
                  )}

                  {result.error && (
                    <pre className="text-xs text-red-400 whitespace-pre-wrap font-mono leading-relaxed bg-red-950/20 rounded-lg p-2">
                      {result.error}
                    </pre>
                  )}
                </div>
              </div>
            )}
          </motion.div>
        )}
      </AnimatePresence>
    </div>
  );
}
