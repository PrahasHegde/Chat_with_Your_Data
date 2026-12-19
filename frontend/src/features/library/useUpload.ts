import { useQueryClient } from "@tanstack/react-query";
import { useCallback } from "react";
import { api } from "@/api/client";
import { keys, useInfo } from "@/api/queries";
import { useFeedback } from "@/components/Feedback";

export function useUpload() {
  const client = useQueryClient();
  const { toast } = useFeedback();
  const { data: info } = useInfo();

  return useCallback(
    async (files: Iterable<File>) => {
      for (const file of files) {
        const extension = file.name.slice(file.name.lastIndexOf(".")).toLowerCase();
        if (info && !info.extensions.includes(extension)) {
          toast(`${file.name} can't be read. Use ${info.extensions.join(", ")}.`, "error");
          continue;
        }
        if (info && file.size > info.max_upload_mb * 1024 * 1024) {
          toast(`${file.name} is larger than ${info.max_upload_mb} MB.`, "error");
          continue;
        }
        try {
          const { document, created } = await api.uploadDocument(file, info?.upload_part_bytes);
          if (!created) toast(`${file.name} is already in your library as ${document.name}.`);
        } catch (error) {
          toast(`${file.name}: ${(error as Error).message}`, "error");
        }
        client.invalidateQueries({ queryKey: keys.documents });
      }
    },
    [client, info, toast],
  );
}
