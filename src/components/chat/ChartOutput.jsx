/**
 * ChartOutput — renders a base64 PNG (matplotlib/seaborn plot).
 *
 * Accepts either a raw base64 string or a full data: URL. Falls back
 * to a placeholder on image load error.
 *
 * Source of base64: captured by the kernel worker
 * (backend/executor/notebook.py) from IOPub `display_data` /
 * `execute_result` messages with `image/png` MIME type.
 */
import React, { useState } from "react";

export default function ChartOutput({ base64 }) {
  const [loadError, setLoadError] = useState(false);

  if (base64 == null || (typeof base64 === "string" && base64.trim() === "")) {
    return null;
  }

  const src =
    typeof base64 === "string" && base64.startsWith("data:")
      ? base64
      : `data:image/png;base64,${base64}`;

  if (loadError) {
    return (
      <div className="my-2 rounded-lg border border-gray-700 bg-gray-800/50 px-3 py-2 text-sm text-gray-400">
        Chart could not be displayed.
      </div>
    );
  }

  return (
    <div className="my-2 rounded-lg overflow-hidden border border-gray-700 bg-white">
      <img
        src={src}
        alt="Chart output"
        className="w-full max-w-2xl mx-auto"
        onError={() => setLoadError(true)}
      />
    </div>
  );
}
