import { Component, type ErrorInfo, type ReactNode } from "react";

interface Props { children: ReactNode; label?: string }
interface State { failed: boolean }

/** Catches render errors and failed lazy-chunk loads, so one broken panel does not blank the page. */
export default class ErrorBoundary extends Component<Props, State> {
  state: State = { failed: false };

  static getDerivedStateFromError(): State { return { failed: true }; }

  componentDidCatch(error: Error, info: ErrorInfo) {
    console.error("UI error", error, info.componentStack);
  }

  render() {
    if (!this.state.failed) return this.props.children;
    return (
      <div className="boundary" role="alert">
        <div className="error-box">
          <b>{this.props.label ?? "Something went wrong"}.</b> This is a problem in the page, not with your question. Reloading usually fixes it.
          <div style={{ marginTop: 10 }}>
            <button type="button" className="btn ghost" onClick={() => window.location.reload()}>Reload the page</button>
          </div>
        </div>
      </div>
    );
  }
}
