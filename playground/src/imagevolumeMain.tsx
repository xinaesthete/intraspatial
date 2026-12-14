import { createRoot } from "react-dom/client";
import { ImageVolume } from "./imagevolume/ImageVolume";

// No StrictMode: its dev-only double mount would bring deck a second GPU device.
const root = document.getElementById("root");
if (root) createRoot(root).render(<ImageVolume />);
