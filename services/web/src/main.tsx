import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import App from "./App";
import { ErrorBoundary } from "./components/ErrorBoundary";
import { applyTheme, readTheme } from "./theme";
import "./styles.css";

applyTheme(readTheme());
const root = document.getElementById("root");
if (!root) throw new Error("Workspace root is missing");
createRoot(root).render(
  <StrictMode>
    <ErrorBoundary>
      <App />
    </ErrorBoundary>
  </StrictMode>,
);
