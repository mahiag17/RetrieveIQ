import { render, screen, waitFor } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import { Header } from "@/components/layout/Header";
import * as healthService from "@/services/healthService";

describe("Header backend connection status", () => {
  it("shows Checking initially and Connected when GET /health succeeds", async () => {
    let resolveHealth!: (val: { status: string }) => void;
    vi.spyOn(healthService, "checkHealth").mockImplementation(
      () =>
        new Promise((resolve) => {
          resolveHealth = resolve;
        }),
    );

    render(<Header title="Documents" onOpenMobileMenu={vi.fn()} />);

    expect(screen.getByText("Checking…")).toBeInTheDocument();

    resolveHealth({ status: "ok" });

    await waitFor(() => {
      expect(screen.getByText("Connected")).toBeInTheDocument();
    });
  });

  it("shows Disconnected when GET /health fails", async () => {
    vi.spyOn(healthService, "checkHealth").mockRejectedValue(
      new Error("Backend down"),
    );

    render(<Header title="Documents" onOpenMobileMenu={vi.fn()} />);

    await waitFor(() => {
      expect(screen.getByText("Disconnected")).toBeInTheDocument();
    });
  });
});
