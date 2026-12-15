import { ControlStudioPage } from "./pages/ControlStudioPage";
import { VideoWallPage } from "./pages/VideoWallPage";

export function App() {
  const path = window.location.pathname.replace(/\/+$/, "") || "/";

  if (path === "/studio" || path === "/control") {
    return <ControlStudioPage />;
  }
  if (path === "/wall/red") {
    return <VideoWallPage mode="red" />;
  }
  if (path === "/wall/blue") {
    return <VideoWallPage mode="blue" />;
  }
  return <VideoWallPage mode="dual" />;
}

export default App;
