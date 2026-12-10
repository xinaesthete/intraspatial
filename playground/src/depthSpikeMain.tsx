import { createRoot } from "react-dom/client";
import { DepthSpike } from "./depthspike/DepthSpike";

// No StrictMode: its dev-only double mount would bring deck a second GPU device.
const root = document.getElementById("root");
if (root) createRoot(root).render(<DepthSpike />);
