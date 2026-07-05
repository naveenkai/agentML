/**
 * TableOutput — renders a pandas-style HTML table safely.
 *
 * The kernel emits DataFrames via display(df) as `text/html`. We pipe
 * that HTML through DOMPurify with a strict tag/attribute allow-list
 * to neutralize any potential XSS (e.g. if a cell value contained a
 * malicious <script> tag).
 */
import React from "react";
import DOMPurify from "dompurify";

export default function TableOutput({ html }) {
  if (!html) return null;

  const sanitized = DOMPurify.sanitize(html, {
    ALLOWED_TAGS: [
      "table", "thead", "tbody", "tfoot", "tr", "th", "td",
      "caption", "colgroup", "col", "span", "div",
    ],
    ALLOWED_ATTR: ["class", "style", "colspan", "rowspan"],
  });

  return (
    <div
      className="my-2 overflow-x-auto rounded-lg border border-gray-700 bg-gray-900 text-sm"
      dangerouslySetInnerHTML={{ __html: sanitized }}
      style={{
        maxHeight: "400px",
        overflowY: "auto",
      }}
    />
  );
}
