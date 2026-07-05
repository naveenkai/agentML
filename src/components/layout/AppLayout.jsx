/**
 * AppLayout — outer chrome (sidebar + main content panel).
 *
 * - Tracks sidebar open/closed state locally
 * - On mount, calls store.loadSessions() to populate the sidebar list
 * - Renders Sidebar + children (always <ChatLayout> in this app)
 * - Toggle button (PanelLeft icon) appears in the top-left when collapsed
 */
import React, { useState, useEffect } from "react";
import { motion } from "framer-motion";
import { PanelLeft } from "lucide-react";
import Sidebar from "./Sidebar";
import useChatStore from "../../store/chatStore";

export default function AppLayout({ children }) {
  const [sidebarOpen, setSidebarOpen] = useState(true);
  const loadSessions = useChatStore((s) => s.loadSessions);

  useEffect(() => {
    loadSessions();
  }, [loadSessions]);

  return (
    <div className="h-screen flex bg-gray-950 overflow-hidden">
      {/* Sidebar overlay for mobile */}
      {sidebarOpen && (
        <motion.div
          initial={{ opacity: 0 }}
          animate={{ opacity: 1 }}
          exit={{ opacity: 0 }}
          className="fixed inset-0 bg-black/40 z-30 lg:hidden"
          onClick={() => setSidebarOpen(false)}
        />
      )}

      {/* Sidebar */}
      <Sidebar isOpen={sidebarOpen} onClose={() => setSidebarOpen(false)} />

      {/* Main content */}
      <motion.main
        animate={{ marginLeft: sidebarOpen ? 280 : 0 }}
        transition={{ duration: 0.2, ease: [0.4, 0, 0.2, 1] }}
        className="flex-1 flex flex-col h-full min-w-0"
      >
        {/* Toggle sidebar button when closed */}
        {!sidebarOpen && (
          <button
            onClick={() => setSidebarOpen(true)}
            className="fixed left-3 top-3 z-50 p-2 text-gray-400 hover:text-white hover:bg-gray-800 rounded-lg transition-colors"
          >
            <PanelLeft className="w-4 h-4" />
          </button>
        )}

        {children}
      </motion.main>
    </div>
  );
}
