import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import "@fontsource-variable/plus-jakarta-sans";
import "@fontsource/instrument-serif/400-italic.css";
import "@xyflow/react/dist/style.css";
import "./styles.css";
import App from "./App";
import ErrorBoundary from "./components/ErrorBoundary";

createRoot(document.getElementById("root")!).render(<StrictMode><ErrorBoundary label="The app failed to start"><App /></ErrorBoundary></StrictMode>);
