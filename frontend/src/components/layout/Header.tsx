import { LogOut, Menu } from "lucide-react";
import { Badge } from "@/components/ui/Badge";
import { Button } from "@/components/ui/Button";
import { useOptionalAuth } from "@/hooks/useAuth";
import {
  useBackendHealth,
  type BackendHealthStatus,
} from "@/hooks/useBackendHealth";
import type { BadgeTone } from "@/types/common";

export interface HeaderProps {
  title: string;
  subtitle?: string;
  onOpenMobileMenu: () => void;
}

const HEALTH_BADGE_CONFIG: Record<
  BackendHealthStatus,
  { tone: BadgeTone; label: string }
> = {
  checking: { tone: "info", label: "Checking…" },
  connected: { tone: "completed", label: "Connected" },
  disconnected: { tone: "failed", label: "Disconnected" },
};

export function Header({ title, subtitle, onOpenMobileMenu }: HeaderProps) {
  const { status, refresh } = useBackendHealth();
  const auth = useOptionalAuth();
  const badge = HEALTH_BADGE_CONFIG[status];

  return (
    <header className="sticky top-0 z-30 flex h-14 shrink-0 items-center justify-between gap-4 border-b border-slate-200 bg-white/95 px-4 backdrop-blur-xs sm:px-6">
      <div className="flex min-w-0 items-center gap-3">
        <button
          type="button"
          onClick={onOpenMobileMenu}
          aria-label="Open navigation menu"
          className="inline-flex h-8 w-8 items-center justify-center rounded-md border border-slate-200 bg-white text-slate-600 hover:bg-slate-50 hover:text-slate-900 lg:hidden"
        >
          <Menu className="h-4 w-4" aria-hidden="true" />
        </button>

        <div className="min-w-0">
          <h1 className="truncate text-base font-semibold tracking-tight text-slate-900">
            {title}
          </h1>
          {subtitle && (
            <p className="hidden truncate text-xs text-slate-500 sm:block">
              {subtitle}
            </p>
          )}
        </div>
      </div>

      <div className="flex shrink-0 items-center gap-2 sm:gap-3">
        <button
          type="button"
          onClick={() => void refresh()}
          title="Refresh backend connection status"
          aria-label={`Backend status: ${badge.label}`}
          className="rounded-md focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-indigo-500"
        >
          <Badge tone={badge.tone} dot>
            <span className="hidden sm:inline">Backend:</span>
            <span className="font-mono text-[11px]">{badge.label}</span>
          </Badge>
        </button>

        {auth?.isAuthenticated && auth.user && (
          <div className="flex items-center gap-2 border-l border-slate-200 pl-2 sm:pl-3">
            <span
              title={auth.user.email}
              className="hidden max-w-[180px] truncate text-xs font-medium text-slate-700 md:inline"
            >
              {auth.user.email}
            </span>
            <Button
              variant="outline"
              size="sm"
              onClick={auth.logout}
              leftIcon={<LogOut className="h-3.5 w-3.5" aria-hidden="true" />}
            >
              Sign out
            </Button>
          </div>
        )}
      </div>
    </header>
  );
}
