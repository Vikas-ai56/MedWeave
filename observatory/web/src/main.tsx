import "@fontsource-variable/geist";
import "@fontsource-variable/geist-mono";
import "./styles/tokens.css";
import "./styles/base.css";
import "./styles/components.css";
import "./styles/shell.css";
import "./styles/views.css";

import { StrictMode } from "react";
import { createRoot } from "react-dom/client";

import { startCloudPolling } from "./api/cloud";
import { startLabPolling } from "./api/lab";
import { App } from "./App";
import { apply, prefsStore } from "./state/prefs";

apply(prefsStore.get());
startLabPolling();
startCloudPolling();

createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <App />
  </StrictMode>,
);
