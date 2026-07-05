/**
 * ModelSelector — dropdown that lists cloud + Ollama models.
 *
 * Data flow:
 *   1. Fetches /api/models/available (cached at module level for 60s)
 *   2. Renders sections for cloud models + Ollama models, gated on
 *      whether the relevant API key is configured
 *   3. Selecting a model POSTs the model ID to /api/settings, which
 *      updates the backend provider/model and persists to disk
 *   4. Calls store.setSettings so the local store stays in sync
 *
 * `invalidateModelsCache()` is exported so <SettingsModal> can force a
 * refresh after the user saves a new API key.
 */
import React, { useState, useRef, useEffect, useCallback } from "react";
import { ChevronDown, Monitor, Loader2, Download } from "lucide-react";
import useChatStore from "../../store/chatStore";
import { fetchAvailableModels, updateSettings, pullModel } from "../../api/client";

// Friendly display names for model IDs
const MODEL_DISPLAY = {
  "claude-sonnet-4-5-20250514": "Claude Sonnet 4.5",
  "claude-opus-4-20250514": "Claude Opus 4",
  "gpt-4o": "GPT-4o",
  "gpt-4o-mini": "GPT-4o Mini",
  "o3-mini": "o3-mini",
};

function getDisplayName(modelId) {
  return MODEL_DISPLAY[modelId] || modelId;
}

// Module-level cache: survives re-renders, cleared on page reload
let _modelsCache = null;
let _cacheTimestamp = 0;
const CACHE_TTL_MS = 60_000; // 60 seconds

/** Invalidate the cache (called externally after settings change) */
export function invalidateModelsCache() {
  _modelsCache = null;
  _cacheTimestamp = 0;
}

export default function ModelSelector() {
  const [open, setOpen] = useState(false);
  const [models, setModels] = useState(_modelsCache);
  const [loading, setLoading] = useState(false);
  const ref = useRef(null);

  const settings = useChatStore((s) => s.settings);
  const setSettings = useChatStore((s) => s.setSettings);

  const currentModel = settings.model || settings.ollamaModel || "qwen3:8b";

  // Close on outside click
  useEffect(() => {
    if (!open) return;
    const handler = (e) => {
      if (ref.current && !ref.current.contains(e.target)) setOpen(false);
    };
    document.addEventListener("mousedown", handler);
    return () => document.removeEventListener("mousedown", handler);
  }, [open]);

  // Fetch models with TTL cache — re-fetches if stale or cache was invalidated
  const handleOpen = useCallback(async () => {
    const willOpen = !open;
    setOpen(willOpen);
    if (willOpen) {
      const isCacheValid = _modelsCache && (Date.now() - _cacheTimestamp < CACHE_TTL_MS);
      if (isCacheValid) {
        setModels(_modelsCache);
        return;
      }
      setLoading(true);
      try {
        const data = await fetchAvailableModels();
        _modelsCache = data;
        _cacheTimestamp = Date.now();
        setModels(data);
        if (data.current) {
          setSettings({
            llmProvider: data.current.provider,
            model: data.current.model,
          });
        }
      } catch (err) {
        console.error("Failed to fetch models:", err);
        // On error, keep stale cache if available
        if (!_modelsCache) {
          setModels({ cloud: [], ollama: [], ollama_available: false });
        }
      } finally {
        setLoading(false);
      }
    }
  }, [open, setSettings]);

  const handleSelect = async (modelId, provider) => {
    setOpen(false);
    setSettings({ llmProvider: provider, model: modelId });
    try {
      await updateSettings({
        ...settings,
        llmProvider: provider,
        model: modelId,
      });
    } catch (err) {
      console.error("Failed to update model:", err);
    }
  };

  // Use backend as source of truth for key validation (it checks format, not just presence)
  const hasAnthropicKey = models?.has_anthropic_key ?? false;
  const hasOpenaiKey = models?.has_openai_key ?? false;

  // Group cloud models by provider
  const anthropicModels = (models?.cloud || []).filter((m) => m.provider === "anthropic");
  const openaiModels = (models?.cloud || []).filter((m) => m.provider === "openai");
  const ollamaModels = models?.ollama || [];

  return (
    <div ref={ref} className="relative">
      {/* Trigger button */}
      <button
        type="button"
        onClick={handleOpen}
        className="flex items-center gap-1 px-2.5 py-1 rounded-full text-xs font-medium bg-gray-800 text-gray-400 hover:text-gray-200 transition-colors border border-gray-700 hover:border-gray-600"
      >
        <span className="max-w-[140px] truncate">{getDisplayName(currentModel)}</span>
        <ChevronDown className="w-3 h-3 flex-shrink-0" />
      </button>

      {/* Dropdown (opens upward) */}
      {open && (
        <div className="absolute bottom-full right-0 mb-1 w-64 bg-gray-900 border border-gray-700 rounded-lg shadow-xl z-50 overflow-hidden">
          {loading ? (
            <div className="flex items-center justify-center py-6">
              <Loader2 className="w-4 h-4 text-gray-400 animate-spin" />
            </div>
          ) : (
            <div className="max-h-80 overflow-y-auto py-1">
              {/* Cloud models */}
              {anthropicModels.length > 0 && (
                <>
                  <div className="px-3 py-1.5 text-[10px] font-semibold text-gray-500 uppercase tracking-wider">
                    Anthropic
                    {!hasAnthropicKey && <span className="text-gray-600 normal-case tracking-normal font-normal ml-1">· no key</span>}
                  </div>
                  {anthropicModels.map((m) => (
                    <ModelItem
                      key={m.id}
                      model={m}
                      isSelected={currentModel === m.id}
                      disabled={!hasAnthropicKey}
                      onClick={() => handleSelect(m.id, m.provider)}
                    />
                  ))}
                </>
              )}

              {openaiModels.length > 0 && (
                <>
                  <div className="px-3 py-1.5 text-[10px] font-semibold text-gray-500 uppercase tracking-wider mt-1">
                    OpenAI
                    {!hasOpenaiKey && <span className="text-gray-600 normal-case tracking-normal font-normal ml-1">· no key</span>}
                  </div>
                  {openaiModels.map((m) => (
                    <ModelItem
                      key={m.id}
                      model={m}
                      isSelected={currentModel === m.id}
                      disabled={!hasOpenaiKey}
                      onClick={() => handleSelect(m.id, m.provider)}
                    />
                  ))}
                </>
              )}

              {(!hasAnthropicKey || !hasOpenaiKey) && (anthropicModels.length > 0 || openaiModels.length > 0) && (
                <p className="px-3 py-1 text-[10px] text-gray-600 italic">
                  Set API keys in Settings
                </p>
              )}

              {/* Divider */}
              {ollamaModels.length > 0 && <div className="border-t border-gray-800 my-1" />}

              {/* Ollama models */}
              {models?.ollama_available && ollamaModels.length > 0 && (
                <>
                  <div className="flex items-center gap-1.5 px-3 py-1.5 text-[10px] font-semibold text-gray-500 uppercase tracking-wider">
                    <Monitor className="w-3 h-3" /> Local (Ollama)
                  </div>
                  {ollamaModels.map((m) => (
                    <ModelItem
                      key={m.id}
                      model={m}
                      isSelected={currentModel === m.id}
                      onClick={() => handleSelect(m.id, "ollama")}
                      size={m.size}
                    />
                  ))}
                  <div className="px-3 py-2 text-[11px] text-gray-500 leading-snug">
                    Pipeline runs 5+ sequential LLM stages. Local models will
                    be slower than cloud APIs — use Chat mode for faster
                    iteration. Best with tool-capable families (qwen, llama3,
                    mistral, command-r).
                  </div>
                </>
              )}

              {/* Onboarding: recommend + one-click download when the user has
                  no usable local model (or Ollama isn't running). */}
              {models &&
                (models.needs_model ||
                  !models.ollama_available ||
                  (models.ollama_available && ollamaModels.length === 0)) && (
                  <>
                    {(anthropicModels.length > 0 || ollamaModels.length > 0) && (
                      <div className="border-t border-gray-800 my-1" />
                    )}
                    <RecommendedModels
                      models={models}
                      onPulled={(name) => {
                        invalidateModelsCache();
                        handleSelect(name, "ollama");
                      }}
                    />
                  </>
                )}
            </div>
          )}
        </div>
      )}
    </div>
  );
}

/**
 * Onboarding panel: recommends vetted, tool-capable models and lets the user
 * download one with a single click (streamed progress). Never auto-downloads —
 * the user chooses. If Ollama isn't running, points them to install it.
 */
function RecommendedModels({ models, onPulled }) {
  const [pull, setPull] = useState(null); // { name, pct, status, error }

  const doPull = async (name) => {
    setPull({ name, pct: 0, status: "starting…" });
    try {
      const ok = await pullModel(name, (evt) => {
        const pct = evt.total ? Math.round(((evt.completed || 0) / evt.total) * 100) : 0;
        setPull((p) => (p && p.name === name ? { ...p, pct, status: evt.status || "" } : p));
      });
      setPull(null);
      if (ok) onPulled?.(name);
    } catch (e) {
      setPull({ name, pct: 0, status: "", error: e.message || "download failed" });
    }
  };

  if (!models.ollama_available) {
    return (
      <div className="px-3 py-2.5 text-xs space-y-1.5">
        <div className="flex items-center gap-1.5 text-gray-300 font-medium">
          <Monitor className="w-3 h-3" /> Ollama isn’t running
        </div>
        <p className="text-gray-500 leading-snug">
          Install it for free, fully-local models — then reopen this menu to pull one.
        </p>
        <a
          href="https://ollama.com/download"
          target="_blank"
          rel="noopener noreferrer"
          className="inline-block text-blue-400 hover:text-blue-300"
        >
          Get Ollama →
        </a>
        <p className="text-gray-600">…or add a cloud API key in Settings.</p>
      </div>
    );
  }

  return (
    <div className="px-2 py-1.5">
      <div className="px-1 pb-1 text-[10px] font-semibold text-gray-500 uppercase tracking-wider flex items-center gap-1.5">
        <Download className="w-3 h-3" /> Get a model — one click
      </div>
      {(models.recommended || []).map((m) => {
        const active = pull && pull.name === m.id;
        return (
          <div key={m.id} className="px-1 py-1.5 rounded hover:bg-gray-800/40">
            <div className="flex items-center justify-between gap-2">
              <div className="min-w-0">
                <div className="text-sm text-gray-200 truncate">
                  {m.name} <span className="text-[10px] text-gray-500">{m.size}</span>
                </div>
                <div className="text-[11px] text-gray-500 leading-snug">{m.note}</div>
              </div>
              <button
                type="button"
                disabled={!!pull}
                onClick={() => doPull(m.id)}
                className="flex-shrink-0 px-2 py-1 text-[11px] rounded-md bg-blue-600/20 text-blue-300 border border-blue-500/30 hover:bg-blue-600/30 disabled:opacity-40 disabled:cursor-not-allowed"
              >
                {active ? `${pull.pct}%` : "Download"}
              </button>
            </div>
            {active && (
              <div className="mt-1.5">
                <div className="h-1 rounded bg-gray-700 overflow-hidden">
                  <div className="h-full bg-blue-500 transition-all" style={{ width: `${pull.pct}%` }} />
                </div>
                <div className="text-[10px] text-gray-500 mt-0.5 truncate">{pull.status}</div>
              </div>
            )}
            {pull && pull.name === m.id && pull.error && (
              <div className="text-[10px] text-red-400 mt-1">{pull.error}</div>
            )}
          </div>
        );
      })}
      <p className="px-1 pt-1 text-[10px] text-gray-600 leading-snug">
        Or in a terminal:{" "}
        <code className="text-gray-400">ollama pull {(models.recommended?.[0] || {}).id}</code>
      </p>
    </div>
  );
}

function ModelItem({ model, isSelected, disabled, onClick, size }) {
  return (
    <button
      type="button"
      onClick={disabled ? undefined : onClick}
      className={`w-full text-left px-3 py-1.5 text-sm flex items-center justify-between transition-colors ${
        isSelected
          ? "bg-blue-600/15 text-blue-400"
          : disabled
          ? "text-gray-600 cursor-not-allowed"
          : "text-gray-300 hover:bg-gray-800 hover:text-white"
      }`}
    >
      <span className="truncate">{getDisplayName(model.id)}</span>
      <span className="flex items-center gap-1.5 flex-shrink-0">
        {size && <span className="text-[10px] text-gray-600">{size}</span>}
        {isSelected && <span className="w-1.5 h-1.5 rounded-full bg-blue-500" />}
      </span>
    </button>
  );
}
