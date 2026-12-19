import { Menu } from "lucide-react";
import { useState } from "react";
import { Route, Routes } from "react-router";
import { useInfo } from "@/api/queries";
import { IconButton } from "@/components/IconButton";
import { Sidebar } from "@/components/Sidebar";
import { ChatPage } from "@/features/chat/ChatPage";
import { DropZone } from "@/features/library/DropZone";
import { SourcePanel } from "@/features/sources/SourcePanel";

export function App() {
  const [menuOpen, setMenuOpen] = useState(false);
  const { isError, refetch } = useInfo();

  return (
    <DropZone>
      <div className="flex h-dvh overflow-hidden">
        {menuOpen && (
          <div
            className="fixed inset-0 z-30 bg-black/40 lg:hidden"
            onClick={() => setMenuOpen(false)}
          />
        )}
        <div
          onKeyDown={(event) => event.key === "Escape" && setMenuOpen(false)}
          className={`fixed inset-y-0 left-0 z-30 w-72 shrink-0 border-r border-line bg-canvas transition-[translate,visibility] lg:visible lg:static lg:translate-x-0 ${
            menuOpen ? "" : "invisible -translate-x-full"
          }`}
        >
          <Sidebar onNavigate={() => setMenuOpen(false)} />
        </div>

        <main className="flex min-w-0 flex-1 flex-col">
          <header className="flex h-12 shrink-0 items-center px-2 lg:hidden">
            <IconButton icon={Menu} label="Open menu" onClick={() => setMenuOpen(true)} />
          </header>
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
            <Route path="*" element={<ChatPage />} />
          </Routes>
        </main>

        <SourcePanel />
      </div>
    </DropZone>
  );
}
