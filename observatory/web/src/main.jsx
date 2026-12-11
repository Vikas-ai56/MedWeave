import "@fontsource-variable/geist";
import "@fontsource-variable/geist-mono";
import "./styles.css";

import { createRoot } from "react-dom/client";

import { LabProvider } from "./api.jsx";
import App from "./App.jsx";

createRoot(document.getElementById("root")).render(
  <LabProvider>
    <App />
  </LabProvider>,
);
