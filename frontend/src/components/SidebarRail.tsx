import React from "react";
import {
  Compass,
  Cpu,
  HardDrive,
  MessageSquare,
  Moon,
  Settings,
  ShieldCheck,
  Sun,
  Terminal,
} from "lucide-react";
import type { NavTab } from "./TopLoaderBar";

interface SidebarRailProps {
  activeTab: NavTab;
  onSelectTab: (tab: NavTab) => void;
  activeDownloadsCount: number;
  authNeedsAttention: boolean;
  openAiRunning: boolean;
  theme: "dark" | "light";
  onToggleTheme: () => void;
}

const NAV_ITEMS: Array<{
  id: NavTab;
  label: string;
  icon: React.ComponentType<{ className?: string }>;
}> = [
  { id: "chat", label: "Chat", icon: MessageSquare },
  { id: "discover", label: "Discover", icon: Compass },
  { id: "drive", label: "My Drive", icon: HardDrive },
  { id: "studio", label: "GPU Studio", icon: Cpu },
  { id: "developer", label: "Developer", icon: Terminal },
  { id: "auth", label: "Auth & Perms", icon: ShieldCheck },
];

export const SidebarRail: React.FC<SidebarRailProps> = ({
  activeTab,
  onSelectTab,
  activeDownloadsCount,
  authNeedsAttention,
  openAiRunning,
  theme,
  onToggleTheme,
}) => {
  return (
    <aside
      className="w-16 shrink-0 flex flex-col items-center justify-between py-3 border-r select-none transition-colors duration-150"
      style={{
        backgroundColor: "var(--color-surface-elevated)",
        borderColor: "var(--color-border)",
      }}
    >
      <nav aria-label="Primary" className="flex flex-col items-center gap-1.5 w-full px-1.5">
        {NAV_ITEMS.map((item) => {
          const Icon = item.icon;
          const active = activeTab === item.id;
          return (
            <button
              key={item.id}
              type="button"
              onClick={() => onSelectTab(item.id)}
              title={item.label}
              aria-current={active ? "page" : undefined}
              className={`group relative w-full flex flex-col items-center justify-center gap-1 py-2 rounded-lg transition-all duration-150 cursor-pointer ${
                active
                  ? "bg-emerald-500/15 text-emerald-400"
                  : "text-[var(--color-muted-foreground)] hover:text-[var(--color-foreground)] hover:bg-[var(--color-muted)]/60"
              }`}
            >
              {active && (
                <span className="absolute left-0 top-2 bottom-2 w-0.5 rounded-r bg-emerald-400" />
              )}
              <div className="relative">
                <Icon className="w-5 h-5" />
                {item.id === "drive" && activeDownloadsCount > 0 && (
                  <span className="absolute -top-1.5 -right-2 min-w-4 h-4 px-1 rounded-full bg-emerald-500 text-slate-950 text-[10px] font-mono-tech font-bold flex items-center justify-center">
                    {activeDownloadsCount}
                  </span>
                )}
                {item.id === "auth" && authNeedsAttention && (
                  <span className="absolute -top-0.5 -right-0.5 w-2 h-2 rounded-full bg-amber-400" />
                )}
                {item.id === "developer" && openAiRunning && (
                  <span className="absolute -top-0.5 -right-0.5 w-2 h-2 rounded-full bg-emerald-400" />
                )}
              </div>
              <span className="text-[10px] font-medium leading-none tracking-tight">
                {item.label}
              </span>
            </button>
          );
        })}
      </nav>

      <div className="flex flex-col items-center gap-1.5 w-full px-1.5">
        <button
          type="button"
          onClick={onToggleTheme}
          title={
            theme === "dark" ? "Switch to Light Mode" : "Switch to Dark Mode"
          }
          className="w-full flex flex-col items-center justify-center gap-1 py-2 rounded-lg text-[var(--color-muted-foreground)] hover:text-[var(--color-foreground)] hover:bg-[var(--color-muted)]/60 transition-colors duration-150 cursor-pointer"
        >
          {theme === "dark" ? (
            <Sun className="w-4 h-4" />
          ) : (
            <Moon className="w-4 h-4" />
          )}
          <span className="text-[10px] leading-none">
            {theme === "dark" ? "Light" : "Dark"}
          </span>
        </button>

        <button
          type="button"
          onClick={() => onSelectTab("auth")}
          title="Settings & Hugging Face Token"
          className="w-full flex flex-col items-center justify-center gap-1 py-2 rounded-lg text-[var(--color-muted-foreground)] hover:text-[var(--color-foreground)] hover:bg-[var(--color-muted)]/60 transition-colors duration-150 cursor-pointer"
        >
          <Settings className="w-4 h-4" />
          <span className="text-[10px] leading-none">Settings</span>
        </button>
      </div>
    </aside>
  );
};
