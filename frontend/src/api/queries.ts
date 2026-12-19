import { keepPreviousData, useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { api } from "./client";
import type { AnalysisRequest, Conversation, ConversationDetail } from "./types";

export const keys = {
  session: ["session"] as const,
  info: ["info"] as const,
  documents: ["documents"] as const,
  conversations: ["conversations"] as const,
  conversation: (id: string) => ["conversation", id] as const,
};

export const useInfo = () =>
  useQuery({ queryKey: keys.info, queryFn: api.info, staleTime: Number.POSITIVE_INFINITY });

export const useDocuments = () =>
  useQuery({
    queryKey: keys.documents,
    queryFn: api.documents,
    // Indexing happens in the background, so poll only while something is in progress.
    refetchInterval: ({ state }) =>
      state.data?.some((d) => d.status === "queued" || d.status === "processing") ? 1000 : false,
  });

/** The contents of a spreadsheet, which never change once it has been read. */
export const useTables = (id: string) =>
  useQuery({
    queryKey: ["tables", id],
    queryFn: () => api.tables(id),
    staleTime: Number.POSITIVE_INFINITY,
  });

export const useAnalysis = (id: string, request: AnalysisRequest) =>
  useQuery({
    queryKey: ["analysis", id, request],
    queryFn: () => api.analysis(id, request),
    placeholderData: keepPreviousData,
    staleTime: Number.POSITIVE_INFINITY,
  });

export const useConversations = (search: string) =>
  useQuery({
    queryKey: [...keys.conversations, search],
    queryFn: () => api.conversations(search),
    placeholderData: keepPreviousData,
  });

export const useConversation = (id: string | undefined) =>
  useQuery({
    queryKey: keys.conversation(id ?? ""),
    queryFn: () => api.conversation(id!),
    enabled: id !== undefined,
  });

export function useDeleteDocument() {
  const client = useQueryClient();
  return useMutation({
    mutationFn: api.deleteDocument,
    onSuccess: () => {
      client.invalidateQueries({ queryKey: keys.documents });
      // Deleting a document also removes it from the scope of chats.
      client.invalidateQueries({ queryKey: ["conversation"] });
    },
  });
}

export function useRetryDocument() {
  const client = useQueryClient();
  return useMutation({
    mutationFn: api.retryDocument,
    onSuccess: () => client.invalidateQueries({ queryKey: keys.documents }),
  });
}

export function useUpdateConversation() {
  const client = useQueryClient();
  return useMutation({
    mutationFn: ({
      id,
      ...changes
    }: { id: string } & Partial<Pick<Conversation, "title" | "document_ids">>) =>
      api.updateConversation(id, changes),
    // Apply at once, so ticking several documents quickly builds on the latest selection.
    onMutate: ({ id, ...changes }) =>
      client.setQueryData<ConversationDetail>(
        keys.conversation(id),
        (old) => old && { ...old, ...changes },
      ),
    onError: (_, { id }) => client.invalidateQueries({ queryKey: keys.conversation(id) }),
    onSettled: () => client.invalidateQueries({ queryKey: keys.conversations }),
    // Run in order, so the last change made is the one the server keeps.
    scope: { id: "update-conversation" },
  });
}

export function useDeleteConversation() {
  const client = useQueryClient();
  return useMutation({
    mutationFn: api.deleteConversation,
    onSuccess: (_, id) => {
      client.removeQueries({ queryKey: keys.conversation(id) });
      client.invalidateQueries({ queryKey: keys.conversations });
    },
  });
}
