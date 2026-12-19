import { Menu, SquarePen } from "lucide-react";
import { useState } from "react";
import { Route, Routes, useMatch, useNavigate } from "react-router";
import { useConversation, useInfo } from "@/api/queries";
import { APP_NAME } from "@/brand";
import { IconButton } from "@/components/IconButton";
import { Sidebar } from "@/components/Sidebar";
import { useBackToClose } from "@/components/useBackToClose";
import { AnalyticsPage } from "@/features/analytics/AnalyticsPage";
import { ChatPage } from "@/features/chat/ChatPage";
import { DropZone } from "@/features/library/DropZone";
import { SourcePanel } from "@/features/sources/SourcePanel";

export function App() {
  const [menuOpen, setMenuOpen] = useState(false);
  const { isError, refetch } = useInfo();
  useBackToClose(menuOpen, () => setMenuOpen(false), "(width < 64rem)");

  return (
    <DropZone>
      <div className="flex h-(--app-height,100dvh) overflow-hidden pr-[env(safe-area-inset-right)] pl-[env(safe-area-inset-left)]">
        {menuOpen && (
          <div
            className="fixed inset-0 z-30 bg-black/40 lg:hidden"
            onClick={() => setMenuOpen(false)}
          />
        )}
        <div
          onKeyDown={(event) => event.key === "Escape" && setMenuOpen(false)}
          className={`fixed inset-y-0 left-0 z-30 w-[min(20rem,88vw)] shrink-0 border-r border-line bg-canvas pt-[env(safe-area-inset-top)] pb-[env(safe-area-inset-bottom)] pl-[env(safe-area-inset-left)] transition-[translate,visibility] lg:visible lg:static lg:w-72 lg:pl-0 lg:translate-x-0 ${
            menuOpen ? "" : "invisible -translate-x-full"
          }`}
        >
          <Sidebar onNavigate={() => setMenuOpen(false)} />
        </div>

        <main className="flex min-w-0 flex-1 flex-col">
          <MobileHeader onMenu={() => setMenuOpen(true)} />
          {isError && (
            <p
              role="alert"
              className="border-b border-line bg-surface px-4 py-2 text-sm text-danger"
            >
              The server can't be reached. Check that it is running, then{" "}
              <button type="button" onClick={() => refetch()} className="font-medium underline">
                try again
              </button>
              .
            </p>
          )}
          <Routes>
            <Route path="/c/:id" element={<ChatPage />} />
            <Route path="/analytics/:id?" element={<AnalyticsPage />} />
            <Route path="*" element={<ChatPage />} />
          </Routes>
        </main>

        <SourcePanel />
      </div>
    </DropZone>
  );
}

function MobileHeader({ onMenu }: { onMenu: () => void }) {
  const id = useMatch("/c/:id")?.params.id;
  const analytics = useMatch("/analytics/*") !== null;
  const { data: conversation } = useConversation(id);
  const navigate = useNavigate();
  return (
    <header className="shrink-0 border-b border-line pt-[env(safe-area-inset-top)] lg:hidden">
      <div className="flex h-12 items-center gap-1 px-2">
        <IconButton icon={Menu} label="Open menu" onClick={onMenu} />
        <span className="min-w-0 flex-1 truncate px-1 font-medium">
          {conversation?.title ?? (analytics ? "Analytics" : APP_NAME)}
        </span>
        {id && <IconButton icon={SquarePen} label="New chat" onClick={() => navigate("/")} />}
      </div>
    </header>
  );
}
