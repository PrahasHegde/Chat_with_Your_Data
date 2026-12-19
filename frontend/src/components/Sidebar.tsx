import { useQuery, useQueryClient } from "@tanstack/react-query";
import {
  ChartColumn,
  Check,
  Download,
  LogOut,
  Pencil,
  Plus,
  Search,
  Trash2,
  X,
} from "lucide-react";
import { type FormEvent, useState } from "react";
import { Link, NavLink, useMatch, useNavigate } from "react-router";
import { api } from "@/api/client";
import {
  keys,
  useConversations,
  useDeleteConversation,
  useUpdateConversation,
} from "@/api/queries";
import type { Conversation } from "@/api/types";
import { APP_NAME } from "@/brand";
import { useAnswers } from "@/features/chat/AnswerProvider";
import { Library } from "@/features/library/Library";
import { useFeedback } from "./Feedback";
import { IconButton } from "./IconButton";
import { ThemeToggle } from "./ThemeToggle";

export function Sidebar({ onNavigate }: { onNavigate: () => void }) {
  const [search, setSearch] = useState("");
  const query = search.trim();
  const { data: conversations, isSuccess } = useConversations(query);
  const navigate = useNavigate();

  return (
    <div className="flex h-full flex-col">
      <header className="flex h-14 shrink-0 items-center gap-2.5 px-4">
        <img src="/favicon.svg" alt="" className="size-7" />
        <span className="flex-1 text-lg font-semibold tracking-tight">{APP_NAME}</span>
        <ThemeToggle />
        <SignOut />
        <IconButton icon={X} label="Close menu" onClick={onNavigate} className="lg:hidden" />
      </header>

      <div className="px-3 pb-3">
        <button
          type="button"
          onClick={() => {
            navigate("/");
            onNavigate();
          }}
          className="flex w-full items-center justify-center gap-2 rounded-lg border border-line bg-surface py-2 font-medium hover:border-muted"
        >
          <Plus size={17} aria-hidden /> New chat
        </button>
        <NavLink
          to="/analytics"
          onClick={onNavigate}
          className={({ isActive }) =>
            `mt-2 flex items-center gap-2.5 rounded-md px-2 py-1.5 text-sm hover:bg-raised pointer-coarse:py-2.5 ${isActive ? "bg-raised font-medium" : ""}`
          }
        >
          <ChartColumn size={17} className="text-muted" aria-hidden /> Analytics
        </NavLink>
      </div>

      <nav aria-label="Chats" className="min-h-24 flex-1 overflow-y-auto px-3 pb-4">
        <h2 className="px-2 py-1.5 text-sm font-medium text-muted">Chats</h2>
        {(search || (conversations?.length ?? 0) > 0) && (
          <label className="mb-1.5 flex items-center gap-2 rounded-md border border-line px-2 text-muted focus-within:border-muted">
            <Search size={15} aria-hidden />
            <input
              type="search"
              value={search}
              onChange={(event) => setSearch(event.target.value)}
              placeholder="Search chats"
              aria-label="Search chats"
              className="min-w-0 flex-1 bg-transparent py-1.5 text-sm text-ink outline-none placeholder:text-muted"
            />
          </label>
        )}
        {isSuccess && conversations.length === 0 && (
          <p className="px-2 text-sm text-muted">
            {query ? "No chats mention this." : "Questions you ask are kept here."}
          </p>
        )}
        <ul>
          {conversations?.map((conversation) => (
            <ChatLink key={conversation.id} conversation={conversation} onNavigate={onNavigate} />
          ))}
        </ul>
      </nav>

      <Library onNavigate={onNavigate} />
    </div>
  );
}

function SignOut() {
  const client = useQueryClient();
  const { toast } = useFeedback();
  const { data: session } = useQuery({ queryKey: keys.session, queryFn: api.session });
  if (!session?.required) return null;

  const signOut = async () => {
    try {
      await api.signOut();
      // A full load also clears open answers and everything cached in memory.
      client.clear();
      location.assign("/");
    } catch (error) {
      toast((error as Error).message, "error");
    }
  };
  return <IconButton icon={LogOut} label="Sign out" onClick={signOut} />;
}

function ChatLink({
  conversation: { id, title },
  onNavigate,
}: {
  conversation: Conversation;
  onNavigate: () => void;
}) {
  const [draft, setDraft] = useState<string | null>(null);
  const { toast, confirm } = useFeedback();
  const { stop } = useAnswers();
  const update = useUpdateConversation();
  const remove = useDeleteConversation();
  const navigate = useNavigate();
  const open = useMatch(`/c/${id}`) !== null;
  const onError = (error: Error) => toast(error.message, "error");

  const rename = (event: FormEvent) => {
    event.preventDefault();
    const next = draft?.trim();
    if (next && next !== title) update.mutate({ id, title: next }, { onError });
    setDraft(null);
  };

  const askToDelete = async () => {
    const agreed = await confirm({
      title: "Delete this chat?",
      body: `“${title}” and its answers will be permanently deleted. Your documents stay.`,
      action: "Delete chat",
    });
    if (!agreed) return;
    stop(id);
    if (open) navigate("/");
    remove.mutate(id, { onError });
  };

  if (draft !== null) {
    return (
      <li>
        <form onSubmit={rename} className="flex items-center gap-1 py-0.5">
          <input
            autoFocus
            value={draft}
            maxLength={120}
            aria-label="Chat name"
            onChange={(event) => setDraft(event.target.value)}
            onKeyDown={(event) => event.key === "Escape" && setDraft(null)}
            className="min-w-0 flex-1 rounded-md border border-line bg-surface px-2 py-1 text-sm"
          />
          <IconButton type="submit" icon={Check} label="Save name" />
        </form>
      </li>
    );
  }

  return (
    <li
      className={`group flex items-center rounded-md pr-1 ${open ? "bg-raised" : "hover:bg-raised"}`}
    >
      <Link
        to={`/c/${id}`}
        onClick={onNavigate}
        title={title}
        aria-current={open ? "page" : undefined}
        className={`min-w-0 flex-1 truncate rounded-md px-2 py-1.5 text-sm ${open ? "font-medium" : ""}`}
      >
        {title}
      </Link>
      <span className="hidden group-focus-within:flex group-hover:flex pointer-coarse:flex">
        <IconButton
          icon={Pencil}
          label={`Rename ${title}`}
          onClick={() => setDraft(title)}
          className="size-7"
        />
        <a
          href={api.exportUrl(id, "docx")}
          download
          aria-label={`Download ${title}`}
          title="Download as a Word document"
          className="grid size-7 place-items-center pointer-coarse:size-10 rounded-md text-muted hover:text-ink"
        >
          <Download size={17} aria-hidden />
        </a>
        <IconButton
          icon={Trash2}
          label={`Delete ${title}`}
          onClick={askToDelete}
          className="size-7"
        />
      </span>
    </li>
  );
}
