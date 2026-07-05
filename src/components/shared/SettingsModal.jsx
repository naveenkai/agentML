/**
 * SettingsModal — edit API keys, persona, Ollama base URL.
 *
 * On save:
 *   1. POSTs to /api/settings (backend writes to .agentml_settings.json)
 *   2. Updates the Zustand store via setSettings (mirrors to localStorage)
 *   3. Calls invalidateModelsCache() so <ModelSelector> re-fetches the
 *      model list with the new keys taken into account
 *
 * Note: passing an empty API key field does NOT clear a stored key
 * (the backend ignores empty strings — see api/routes/settings.py).
 */
import React, { useState } from "react";
import { X, Key, Settings, Sparkles, Monitor } from "lucide-react";
import useChatStore from "../../store/chatStore";
import { updateSettings } from "../../api/client";
import { invalidateModelsCache } from "../chat/ModelSelector";

export default function SettingsModal({ isOpen, onClose }) {
  const settings = useChatStore((s) => s.settings);
  const setSettings = useChatStore((s) => s.setSettings);

  const [anthropicKey, setAnthropicKey] = useState(settings.anthropicApiKey || "");
  const [openaiKey, setOpenaiKey] = useState(settings.openaiApiKey || "");
  const [persona, setPersona] = useState(settings.persona || "normal");
  const [ollamaBaseUrl, setOllamaBaseUrl] = useState(settings.ollamaBaseUrl || "http://localhost:11434");
  const [saving, setSaving] = useState(false);

  if (!isOpen) return null;

  const handleSave = async () => {
    setSaving(true);
    try {
      await updateSettings({
        anthropicApiKey: anthropicKey,
        openaiApiKey: openaiKey,
        persona,
        ollamaBaseUrl,
      });
      setSettings({
        anthropicApiKey: anthropicKey,
        openaiApiKey: openaiKey,
        persona,
        ollamaBaseUrl,
      });
      invalidateModelsCache(); // Force re-fetch on next dropdown open
      onClose();
    } catch (err) {
      console.error("Settings save failed:", err);
    } finally {
      setSaving(false);
    }
  };

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/60">
      <div className="bg-gray-800 rounded-xl w-full max-w-md p-6 shadow-2xl border border-gray-700">
        <div className="flex items-center justify-between mb-6">
          <h2 className="text-lg font-semibold text-white flex items-center gap-2">
            <Settings className="w-5 h-5" />
            Settings
          </h2>
          <button onClick={onClose} className="text-gray-400 hover:text-white">
            <X className="w-5 h-5" />
          </button>
        </div>

        <p className="text-xs text-gray-400 mb-4">
          Add your API keys below. Use the model selector in the chat bar to switch models.
        </p>

        <div className="space-y-4">
          {/* Anthropic API Key */}
          <div>
            <label htmlFor="settings-anthropic-key" className="block text-sm font-medium text-gray-300 mb-1">
              <Key className="w-3.5 h-3.5 inline mr-1" />
              Anthropic API Key
            </label>
            <input
              id="settings-anthropic-key"
              type="password"
              value={anthropicKey}
              onChange={(e) => setAnthropicKey(e.target.value)}
              placeholder="sk-ant-..."
              className="w-full bg-gray-700 border border-gray-600 rounded-lg px-3 py-2 text-white text-sm focus:outline-none focus:ring-2 focus:ring-blue-500"
            />
          </div>

          {/* OpenAI API Key */}
          <div>
            <label htmlFor="settings-openai-key" className="block text-sm font-medium text-gray-300 mb-1">
              <Key className="w-3.5 h-3.5 inline mr-1" />
              OpenAI API Key
            </label>
            <input
              id="settings-openai-key"
              type="password"
              value={openaiKey}
              onChange={(e) => setOpenaiKey(e.target.value)}
              placeholder="sk-..."
              className="w-full bg-gray-700 border border-gray-600 rounded-lg px-3 py-2 text-white text-sm focus:outline-none focus:ring-2 focus:ring-blue-500"
            />
          </div>

          <p className="text-xs text-gray-500">
            Keys are stored locally in plaintext and persist across restarts.
          </p>

          {/* Divider */}
          <div className="border-t border-gray-700" />

          {/* Ollama Base URL */}
          <div>
            <label htmlFor="settings-ollama-url" className="block text-sm font-medium text-gray-300 mb-1">
              <Monitor className="w-3.5 h-3.5 inline mr-1" />
              Ollama Base URL
            </label>
            <input
              id="settings-ollama-url"
              type="url"
              value={ollamaBaseUrl}
              onChange={(e) => setOllamaBaseUrl(e.target.value)}
              placeholder="http://localhost:11434"
              className="w-full bg-gray-700 border border-gray-600 rounded-lg px-3 py-2 text-white text-sm focus:outline-none focus:ring-2 focus:ring-blue-500"
            />
            <p className="text-xs text-gray-500 mt-1">
              Default Ollama address. Change only if running on a different host/port.
            </p>
          </div>

          {/* Persona */}
          <div>
            <label htmlFor="settings-persona" className="block text-sm font-medium text-gray-300 mb-1">
              <Sparkles className="w-3.5 h-3.5 inline mr-1" />
              Persona
            </label>
            <select
              id="settings-persona"
              value={persona}
              onChange={(e) => setPersona(e.target.value)}
              className="w-full bg-gray-700 border border-gray-600 rounded-lg px-3 py-2 text-white text-sm focus:outline-none focus:ring-2 focus:ring-blue-500"
            >
              <option value="normal">Normal (Professional)</option>
              <option value="quirky">Quirky (Fun & Playful)</option>
            </select>
          </div>
        </div>

        <div className="mt-6 flex gap-3">
          <button
            onClick={onClose}
            className="flex-1 px-4 py-2 bg-gray-700 text-gray-300 rounded-lg hover:bg-gray-600 text-sm"
          >
            Cancel
          </button>
          <button
            onClick={handleSave}
            disabled={saving}
            className="flex-1 px-4 py-2 bg-blue-600 text-white rounded-lg hover:bg-blue-500 disabled:opacity-50 disabled:cursor-not-allowed text-sm"
          >
            {saving ? "Saving..." : "Save Settings"}
          </button>
        </div>
      </div>
    </div>
  );
}
