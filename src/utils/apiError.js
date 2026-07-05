/**
 * Normalize axios/FastAPI errors into a single user-facing message.
 * @param {Error} err - Caught error (e.g. from axios)
 * @param {string} fallback - Fallback prefix when no detail (e.g. "Upload failed", "Failed to start pipeline")
 * @returns {string} User-facing error message
 */
export function getApiErrorMessage(err, fallback = "Request failed") {
  const detail = err.response?.data?.detail;
  const status = err.response?.status;

  if (detail !== undefined && detail !== null) {
    if (Array.isArray(detail)) {
      const first = detail[0];
      const msg = first?.msg ?? (typeof first === "string" ? first : JSON.stringify(first));
      return msg || fallback;
    }
    return String(detail);
  }

  if (!err.response) {
    return `${fallback}. Check that the backend server is running and try again.`;
  }

  switch (status) {
    case 413:
      return "File too large. Try a smaller CSV.";
    case 415:
      return "Unsupported file type. Use a CSV file.";
    default:
      if (status >= 500) {
        return "Server error. Try again later.";
      }
      return fallback;
  }
}
