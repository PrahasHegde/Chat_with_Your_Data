import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import { BrowserRouter } from "react-router";
import { ApiError } from "@/api/client";
import { App } from "@/App";
import { fitAboveKeyboard } from "@/components/device";
import { ErrorBoundary } from "@/components/ErrorBoundary";
import { FeedbackProvider } from "@/components/Feedback";
import { AnswerProvider } from "@/features/chat/AnswerProvider";
import { SessionGate } from "@/features/session/SessionGate";
import { SourcePanelProvider } from "@/features/sources/SourcePanel";
import "./index.css";

const queryClient = new QueryClient({
  defaultOptions: {
    queries: {
      staleTime: 30_000,
      // The server's refusals are final; only unreachable or failing servers are worth retrying.
      retry: (count, error) =>
        count < 2 && !(error instanceof ApiError && error.status >= 400 && error.status < 500),
    },
  },
});

fitAboveKeyboard();

createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <ErrorBoundary>
      <QueryClientProvider client={queryClient}>
        <SessionGate>
          <BrowserRouter>
            <FeedbackProvider>
              <AnswerProvider>
                <SourcePanelProvider>
                  <App />
                </SourcePanelProvider>
              </AnswerProvider>
            </FeedbackProvider>
          </BrowserRouter>
        </SessionGate>
      </QueryClientProvider>
    </ErrorBoundary>
  </StrictMode>,
);
