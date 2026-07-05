/**
 * Sidebar — session list + new chat + rename + delete.
 *
 * Reads from store: sessions, sessionId, switchSession, deleteSession,
 *                   renameSession, newChat
 *
 * Local state:
 *   - confirmDeleteId  → inline two-step delete confirmation
 *   - editingId/editName → inline rename (double-click to start, Enter
 *                          to save, Esc to cancel)
 *
 * Each session row shows: name, stage chip (color-coded), last-updated date.
 */
import React, { useState, useRef, useEffect } from "react";
import { motion, AnimatePresence } from "framer-motion";
import {
  Plus,
  Trash2,
  PanelLeftClose,
  Database,
  Pencil,
} from "lucide-react";
import useChatStore from "../../store/chatStore";

const STAGE_LABELS = {
  idle: "New",
  eda: "EDA",
  preprocessing: "Prep",
  feature_engineering: "Features",
  modeling: "Training",
  evaluation: "Eval",
  complete: "Done",
};

const STAGE_COLORS = {
  idle: "bg-gray-600",
  eda: "bg-blue-500",
  preprocessing: "bg-amber-500",
  feature_engineering: "bg-purple-500",
  modeling: "bg-emerald-500",
  evaluation: "bg-rose-500",
  complete: "bg-green-500",
};

export default function Sidebar({ isOpen, onClose }) {
  const sessions = useChatStore((s) => s.sessions);
  const sessionId = useChatStore((s) => s.sessionId);
  const switchSession = useChatStore((s) => s.switchSession);
  const deleteSession = useChatStore((s) => s.deleteSession);
  const renameSession = useChatStore((s) => s.renameSession);
  const newChat = useChatStore((s) => s.newChat);

  const [confirmDeleteId, setConfirmDeleteId] = useState(null);
  const [editingId, setEditingId] = useState(null);
  const [editName, setEditName] = useState("");
  const editInputRef = useRef(null);

  useEffect(() => {
    if (editingId && editInputRef.current) editInputRef.current.focus();
  }, [editingId]);

  const handleStartRename = (e, session) => {
    e.stopPropagation();
    const display = session.name || session.file_name || "Untitled";
    setEditingId(session.id);
    setEditName(display);
  };

  const handleSaveRename = () => {
    if (!editingId || !editName.trim()) {
      setEditingId(null);
      return;
    }
    renameSession(editingId, editName.trim());
    setEditingId(null);
  };

  return (
    <motion.aside
      initial={{ x: -280 }}
      animate={{ x: isOpen ? 0 : -280 }}
      transition={{ duration: 0.2, ease: [0.4, 0, 0.2, 1] }}
      className="fixed left-0 top-0 bottom-0 w-[280px] bg-gray-900 border-r border-gray-800 z-40 flex flex-col"
    >
      {/* Header */}
      <div className="flex items-center justify-between px-4 py-3 border-b border-gray-800">
        <span className="text-sm font-medium text-gray-300">Sessions</span>
        <button
          onClick={onClose}
          className="p-1.5 text-gray-400 hover:text-white hover:bg-gray-800 rounded-lg transition-colors"
        >
          <PanelLeftClose className="w-4 h-4" />
        </button>
      </div>

      {/* New Chat Button */}
      <div className="px-3 py-2">
        <button
          onClick={newChat}
          className="w-full flex items-center gap-2 px-3 py-2 text-sm text-gray-300 hover:text-white hover:bg-gray-800 rounded-lg transition-colors border border-gray-700 border-dashed"
        >
          <Plus className="w-4 h-4" />
          New Chat
        </button>
      </div>

      {/* Session List */}
      <div className="flex-1 overflow-y-auto px-2 py-1 space-y-0.5">
        <AnimatePresence mode="popLayout">
          {sessions.map((session) => (
            <motion.div
              key={session.id}
              layout
              initial={{ opacity: 0, y: -8 }}
              animate={{ opacity: 1, y: 0 }}
              exit={{ opacity: 0, x: -20 }}
              transition={{ duration: 0.2 }}
              onClick={() => switchSession(session.id)}
              className={`group flex items-center gap-2.5 px-3 py-2.5 rounded-lg cursor-pointer transition-colors ${
                sessionId === session.id
                  ? "bg-gray-800 text-white"
                  : "text-gray-400 hover:text-gray-200 hover:bg-gray-800/50"
              }`}
            >
              <div className="flex-shrink-0">
                <Database className="w-4 h-4 opacity-50" />
              </div>

              <div className="flex-1 min-w-0">
                {editingId === session.id ? (
                  <input
                    ref={editInputRef}
                    type="text"
                    value={editName}
                    onChange={(e) => setEditName(e.target.value)}
                    onBlur={handleSaveRename}
                    onKeyDown={(e) => {
                      if (e.key === "Enter") handleSaveRename();
                      if (e.key === "Escape") setEditingId(null);
                    }}
                    onClick={(e) => e.stopPropagation()}
                    className="w-full text-sm bg-gray-800 text-white border border-gray-600 rounded px-1.5 py-0.5 focus:outline-none focus:ring-1 focus:ring-blue-500"
                  />
                ) : (
                  <div className="flex items-center gap-1.5 min-w-0">
                    <div
                      className="text-sm truncate flex-1"
                      onDoubleClick={(e) => handleStartRename(e, session)}
                    >
                      {session.name || session.file_name || "Untitled"}
                    </div>
                    <button
                      type="button"
                      onClick={(e) => handleStartRename(e, session)}
                      className="flex-shrink-0 p-0.5 opacity-0 group-hover:opacity-100 text-gray-500 hover:text-gray-300 transition-all"
                      title="Rename"
                    >
                      <Pencil className="w-3 h-3" />
                    </button>
                  </div>
                )}
                <div className="flex items-center gap-2 mt-0.5">
                  <span
                    className={`text-[10px] px-1.5 py-0.5 rounded-full text-white ${
                      STAGE_COLORS[session.stage] || STAGE_COLORS.idle
                    }`}
                  >
                    {STAGE_LABELS[session.stage] || "New"}
                  </span>
                  <span className="text-[10px] text-gray-500">
                    {new Date(session.updated_at).toLocaleDateString()}
                  </span>
                </div>
              </div>

              {/* Delete with confirmation */}
              {confirmDeleteId === session.id ? (
                <div
                  className="flex items-center gap-1 flex-shrink-0"
                  onClick={(e) => e.stopPropagation()}
                >
                  <button
                    onClick={() => {
                      deleteSession(session.id);
                      setConfirmDeleteId(null);
                    }}
                    className="text-[10px] px-1.5 py-0.5 bg-red-600 text-white rounded hover:bg-red-500"
                  >
                    Delete
                  </button>
                  <button
                    onClick={() => setConfirmDeleteId(null)}
                    className="text-[10px] px-1.5 py-0.5 bg-gray-700 text-gray-300 rounded hover:bg-gray-600"
                  >
                    Cancel
                  </button>
                </div>
              ) : (
                <button
                  onClick={(e) => {
                    e.stopPropagation();
                    setConfirmDeleteId(session.id);
                  }}
                  className="flex-shrink-0 p-1 opacity-0 group-hover:opacity-100 text-gray-500 hover:text-red-400 transition-all"
                >
                  <Trash2 className="w-3.5 h-3.5" />
                </button>
              )}
            </motion.div>
          ))}
        </AnimatePresence>

        {sessions.length === 0 && (
          <div className="text-center text-gray-600 text-xs py-8">
            No sessions yet. Upload a CSV to start.
          </div>
        )}
      </div>
    </motion.aside>
  );
}
