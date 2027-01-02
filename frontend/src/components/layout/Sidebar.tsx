import {
  BarChart3,
  BookOpenCheck,
  FileText,
  GitCompareArrows,
  MessageSquare,
  PanelLeftClose,
  PanelLeftOpen,
  X,
} from "lucide-react";
import { NavLink } from "react-router-dom";
import { cn } from "@/lib/utils";
import { API_BASE_URL } from "@/services/config";

export interface SidebarProps {
  collapsed: boolean;
  onToggleCollapse: () => void;
  mobileOpen: boolean;
  onCloseMobile: () => void;
}

const NAV_ITEMS = [
  {
    to: "/chat",
    label: "Chat",
    icon: MessageSquare,
    description: "Cited research Q&A",
  },
  {
    to: "/compare",
    label: "Compare Documents",
    icon: GitCompareArrows,
    description: "Cross-paper analysis",
  },
  {
    to: "/documents",
    label: "Documents",
    icon: FileText,
    description: "Upload & ingestion",
  },
  {
    to: "/evaluations",
    label: "Evaluations",
    icon: BarChart3,
    description: "Phase 6 & 7 runs",
  },
] as const;

export function Sidebar({
  collapsed,
  onToggleCollapse,
  mobileOpen,
  onCloseMobile,
}: SidebarProps) {
  return (
    <>
      {mobileOpen && (
        <div
          className="fixed inset-0 z-40 bg-slate-900/40 backdrop-blur-[1px] lg:hidden"
          onClick={onCloseMobile}
          aria-hidden="true"
        />
      )}

      <aside
        aria-label="Primary navigation"
        className={cn(
          "fixed inset-y-0 left-0 z-50 flex flex-col border-r border-slate-200 bg-white transition-all duration-200 lg:static lg:translate-x-0",
          collapsed ? "w-64 lg:w-16" : "w-64",
          mobileOpen ? "translate-x-0" : "-translate-x-full",
        )}
      >
        <div
          className={cn(
            "flex h-14 items-center border-b border-slate-200 px-3.5",
            collapsed ? "lg:justify-center lg:px-2" : "justify-between",
          )}
        >
          <NavLink
            to="/chat"
            onClick={onCloseMobile}
            className="flex items-center gap-2.5 min-w-0 focus-visible:outline-none"
          >
            <div className="flex h-8 w-8 shrink-0 items-center justify-center rounded-md bg-indigo-600 text-white shadow-xs">
              <BookOpenCheck className="h-4 w-4" aria-hidden="true" />
            </div>
            <div className={cn("min-w-0", collapsed && "lg:hidden")}>
              <span className="block truncate text-sm font-semibold tracking-tight text-slate-900">
                RetrieveIQ
              </span>
              <span className="block truncate text-[11px] text-slate-500">
                Evidence-First RAG
              </span>
            </div>
          </NavLink>

          <button
            type="button"
            onClick={onCloseMobile}
            aria-label="Close navigation drawer"
            className="rounded-md p-1.5 text-slate-500 hover:bg-slate-100 hover:text-slate-800 lg:hidden"
          >
            <X className="h-4 w-4" aria-hidden="true" />
          </button>

          {!collapsed && (
            <button
              type="button"
              onClick={onToggleCollapse}
              aria-label="Collapse sidebar"
              title="Collapse sidebar"
              className="hidden rounded-md p-1.5 text-slate-400 transition-colors hover:bg-slate-100 hover:text-slate-700 lg:inline-flex"
            >
              <PanelLeftClose className="h-4 w-4" aria-hidden="true" />
            </button>
          )}
        </div>

        {collapsed && (
          <div className="hidden justify-center border-b border-slate-200 py-2 lg:flex">
            <button
              type="button"
              onClick={onToggleCollapse}
              aria-label="Expand sidebar"
              title="Expand sidebar"
              className="rounded-md p-1.5 text-slate-400 transition-colors hover:bg-slate-100 hover:text-slate-700"
            >
              <PanelLeftOpen className="h-4 w-4" aria-hidden="true" />
            </button>
          </div>
        )}

        <nav className="flex-1 space-y-1 p-2.5">
          {NAV_ITEMS.map(({ to, label, icon: Icon }) => (
            <NavLink
              key={to}
              to={to}
              onClick={onCloseMobile}
              title={collapsed ? label : undefined}
              className={({ isActive }) =>
                cn(
                  "flex items-center gap-3 rounded-md border px-2.5 py-2 text-sm font-medium transition-colors",
                  collapsed && "lg:justify-center lg:px-2",
                  isActive
                    ? "border-indigo-200 bg-indigo-50 text-indigo-700"
                    : "border-transparent text-slate-600 hover:bg-slate-100 hover:text-slate-900",
                )
              }
            >
              <Icon className="h-4 w-4 shrink-0" aria-hidden="true" />
              <span className={cn("truncate", collapsed && "lg:hidden")}>
                {label}
              </span>
            </NavLink>
          ))}
        </nav>

        <div
          className={cn(
            "border-t border-slate-200 p-3 text-[11px] text-slate-500",
            collapsed && "lg:hidden",
          )}
        >
          <div className="flex items-center justify-between gap-2">
            <span>API Prefix</span>
            <code className="rounded bg-slate-100 px-1.5 py-0.5 font-mono text-[11px] text-slate-700">
              {API_BASE_URL}
            </code>
          </div>
        </div>
      </aside>
    </>
  );
}
