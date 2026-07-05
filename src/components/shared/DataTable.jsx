/**
 * DataTable — generic HTML table for an array of plain objects.
 *
 * Currently unused — kept as a reusable component. The inline data
 * preview after CSV upload is rendered by `DataPreviewTable` inside
 * `MessageBubble.jsx` instead.
 */
import React from "react";

export default function DataTable({ data, maxRows = 20 }) {
  if (!data || data.length === 0) {
    return <p className="text-gray-500 text-sm">No data to display</p>;
  }

  const columns = Object.keys(data[0]);
  const rows = data.slice(0, maxRows);

  return (
    <div className="overflow-x-auto border border-gray-700 rounded-lg">
      <table className="min-w-full text-sm text-gray-300">
        <thead>
          <tr className="bg-gray-800">
            {columns.map((col) => (
              <th
                key={col}
                className="px-3 py-2 text-left font-medium text-gray-400 border-b border-gray-700 whitespace-nowrap"
              >
                {col}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {rows.map((row, i) => (
            <tr
              key={i}
              className={i % 2 === 0 ? "bg-gray-900" : "bg-gray-850"}
            >
              {columns.map((col) => (
                <td
                  key={col}
                  className="px-3 py-1.5 border-b border-gray-800 whitespace-nowrap max-w-[200px] truncate"
                >
                  {row[col] === null || row[col] === undefined ? (
                    <span className="text-gray-600 italic">null</span>
                  ) : (
                    String(row[col])
                  )}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
      {data.length > maxRows && (
        <p className="text-xs text-gray-500 p-2">
          Showing {maxRows} of {data.length} rows
        </p>
      )}
    </div>
  );
}
