import { useQuery, useQueryClient } from "@tanstack/react-query";
import { type FormEvent, type ReactNode, useEffect, useState } from "react";
import { api, SIGNED_OUT } from "@/api/client";
import { keys } from "@/api/queries";
import { APP_NAME } from "@/brand";

/** Shows the sign-in page when the server asks for a password, and the app otherwise. */
export function SessionGate({ children }: { children: ReactNode }) {
  const client = useQueryClient();
  const { data: session, isPending } = useQuery({ queryKey: keys.session, queryFn: api.session });

  useEffect(() => {
    const onSignedOut = () => client.setQueryData(keys.session, { required: true, signed_in: false });
    window.addEventListener(SIGNED_OUT, onSignedOut);
    return () => window.removeEventListener(SIGNED_OUT, onSignedOut);
  }, [client]);

  if (isPending) return null;
  // If the server can't be reached, the app itself explains that.
  return session && !session.signed_in ? <SignIn /> : children;
}

function SignIn() {
  const client = useQueryClient();
  const [password, setPassword] = useState("");
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  const submit = async (event: FormEvent) => {
    event.preventDefault();
    setBusy(true);
    setError(null);
    try {
      const session = await api.signIn(password);
      // Drop anything that failed to load while signed out.
      client.removeQueries({ predicate: ({ queryKey }) => queryKey[0] !== keys.session[0] });
      client.setQueryData(keys.session, session);
    } catch (failure) {
      setError((failure as Error).message);
      setBusy(false);
    }
  };

  return (
    <main className="grid min-h-dvh place-items-center p-4">
      <form onSubmit={submit} className="w-full max-w-sm">
        <img src="/favicon.svg" alt="" className="size-12" />
        <h1 className="mt-5 text-2xl font-semibold tracking-tight">Sign in to {APP_NAME}</h1>
        <label htmlFor="password" className="mt-6 block text-sm font-medium">
          Password
        </label>
        <input
          id="password"
          type="password"
          autoFocus
          required
          autoComplete="current-password"
          value={password}
          onChange={(event) => setPassword(event.target.value)}
          aria-invalid={error !== null}
          aria-describedby="sign-in-error"
          className="mt-1.5 w-full rounded-lg border border-line bg-surface px-3 py-2"
        />
        <p id="sign-in-error" role="alert" className="mt-2 text-sm text-danger empty:hidden">
          {error}
        </p>
        <button
          type="submit"
          disabled={busy}
          className="mt-4 w-full rounded-lg bg-primary py-2 font-medium text-on-primary disabled:opacity-60"
        >
          {busy ? "Signing in…" : "Sign in"}
        </button>
      </form>
    </main>
  );
}
