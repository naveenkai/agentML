/**
 * Top-level layout composition.
 *
 * Two layers:
 *   <AppLayout>   — outer chrome: sidebar + main panel toggle
 *     <ChatLayout> — header, banners, message list, chat input, settings modal
 *
 * That's it. All state lives in the Zustand store (`src/store/chatStore.js`)
 * and is read by child components via selector hooks.
 */
import AppLayout from "./components/layout/AppLayout";
import ChatLayout from "./components/chat/ChatLayout";

function App() {
  return (
    <AppLayout>
      <ChatLayout />
    </AppLayout>
  );
}

export default App;
