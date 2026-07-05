/**
 * ChatInput — bottom-of-screen input bar.
 *
 * Combines:
 *   - A drag-drop dropzone (react-dropzone) for CSV upload anywhere
 *     in the input area (.csv only, ≤50MB, multi-file allowed)
 *   - A paperclip button for file picker
 *   - <ModelSelector> chip row above the textarea
 *   - Auto-growing textarea (Enter submits, Shift+Enter newlines)
 *   - Send button → becomes a Stop button while isStreaming
 *
 * All callbacks (onSend/onUpload/onStop) come from <ChatLayout>, which
 * routes them to the corresponding store action.
 */
import React, { useState, useRef, useCallback } from "react";
import { Send, Square, Paperclip } from "lucide-react";
import { useDropzone } from "react-dropzone";
import ModelSelector from "./ModelSelector";

export default function ChatInput({ onSend, onUpload, onStop, isLoading, isStreaming, hasSession }) {
  const [text, setText] = useState("");
  const [dragActive, setDragActive] = useState(false);
  const inputRef = useRef(null);

  const onDrop = useCallback(
    (acceptedFiles) => {
      if (acceptedFiles.length > 0) {
        onUpload(acceptedFiles);
      }
      setDragActive(false);
    },
    [onUpload]
  );

  const { getRootProps, getInputProps, open } = useDropzone({
    onDrop,
    accept: { "text/csv": [".csv"] },
    noClick: true,
    noKeyboard: true,
    multiple: true,
    maxSize: 50 * 1024 * 1024, // 50 MB — matches backend limit
    onDropRejected: (rejections) => {
      const msg = rejections[0]?.errors?.[0]?.message || "File rejected";
      alert(msg.includes("large") ? "File too large. Maximum size is 50 MB." : msg);
    },
    onDragEnter: () => setDragActive(true),
    onDragLeave: () => setDragActive(false),
  });

  const handleSubmit = (e) => {
    e.preventDefault();
    if (!text.trim() || isLoading) return;
    onSend(text.trim());
    setText("");
  };

  const handleKeyDown = (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      handleSubmit(e);
    }
  };

  return (
    <div {...getRootProps()} className="relative">
      {/* Drag overlay */}
      {dragActive && (
        <div className="absolute inset-0 bg-blue-500/10 border-2 border-dashed border-blue-500 rounded-xl z-10 flex items-center justify-center -top-20">
          <div className="text-blue-400 text-sm font-medium">Drop CSV file(s) here</div>
        </div>
      )}

      <input {...getInputProps()} />

      <form onSubmit={handleSubmit} className="max-w-4xl mx-auto px-4 pb-4">
        {/* Model selector */}
        <div className="flex items-center gap-1 mb-2">
          <div className="flex-1" />
          <ModelSelector />
        </div>

        <div className="flex items-end gap-2 bg-gray-800 border border-gray-700 rounded-xl px-3 py-2 focus-within:ring-2 focus-within:ring-blue-500 focus-within:border-blue-500 transition-all">
          {/* File upload button */}
          <button
            type="button"
            onClick={open}
            className="text-gray-400 hover:text-white transition-colors p-1.5 rounded-lg hover:bg-gray-700"
            title="Upload CSV"
            aria-label="Upload CSV file"
          >
            <Paperclip className="w-5 h-5" />
          </button>

          {/* Text input */}
          <textarea
            ref={inputRef}
            value={text}
            onChange={(e) => setText(e.target.value)}
            onKeyDown={handleKeyDown}
            placeholder={
              hasSession
                ? "Ask about your data, plot charts, or say 'train a model'..."
                : "Ask a data science question, or upload a CSV..."
            }
            disabled={isLoading && !isStreaming}
            rows={1}
            className="flex-1 bg-transparent text-white placeholder-gray-500 text-sm resize-none focus:outline-none py-1.5 max-h-32"
            style={{ minHeight: "24px" }}
            onInput={(e) => {
              e.target.style.height = "24px";
              e.target.style.height = Math.min(e.target.scrollHeight, 128) + "px";
            }}
          />

          {/* Send / Stop button */}
          {isStreaming ? (
            <button
              type="button"
              onClick={onStop}
              className="bg-gray-200 hover:bg-white text-gray-900 rounded-lg p-1.5 transition-colors"
              title="Stop generating"
              aria-label="Stop generating"
            >
              <Square className="w-5 h-5" fill="currentColor" />
            </button>
          ) : (
            <button
              type="submit"
              disabled={!text.trim() || isLoading}
              className="text-white bg-blue-600 hover:bg-blue-500 disabled:bg-gray-700 disabled:text-gray-500 rounded-lg p-1.5 transition-colors"
              aria-label="Send message"
            >
              <Send className="w-5 h-5" />
            </button>
          )}
        </div>

        {!hasSession && (
          <p className="text-xs text-gray-500 text-center mt-2">
            Drop CSV file(s) to work with data, or just start chatting
          </p>
        )}
      </form>
    </div>
  );
}
