import { Component, type ReactNode } from "react";

/** Shows a way out instead of a blank page when something fails to render. */
export class ErrorBoundary extends Component<{ children: ReactNode }, { failed: boolean }> {
  state = { failed: false };

  static getDerivedStateFromError() {
    return { failed: true };
  }

  render() {
    if (!this.state.failed) return this.props.children;
    return (
      <div role="alert" className="m-auto p-6 text-center">
        <h1 className="text-xl font-semibold">This page stopped working</h1>
        <p className="mt-2 text-muted">Your documents and chats are safe on the server.</p>
        <button
          type="button"
          onClick={() => location.reload()}
          className="mt-5 rounded-lg bg-primary px-4 py-2 font-medium text-on-primary"
        >
          Reload
        </button>
      </div>
    );
  }
}
