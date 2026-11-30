import { create } from "zustand";
import { saveToolToggles, type Connection } from "@/api/settings";
import { listEngines } from "@/api/conversations";
import { useConversationsStore } from "@/store/conversations";

interface ConnectionSettingsState {
  disabledTools: string[];
  disabledConnections: string[];
  saving: boolean;

  // Derived helpers (avoid re-creating Sets on every call site)
  isToolDisabled: (name: string) => boolean;
  isConnectionDisabled: (name: string) => boolean;

  // Called once on modal open to hydrate from the API response
  initialize: (connections: Connection[]) => void;

  // Atomic toggle actions — each patches state and persists in one call
  toggleTool: (name: string, currentlyEnabled: boolean) => Promise<void>;
  toggleConnection: (name: string, enable: boolean) => Promise<void>;
}

export const useConnectionSettingsStore = create<ConnectionSettingsState>((set, get) => ({
  disabledTools: [],
  disabledConnections: [],
  saving: false,

  isToolDisabled: (name) => get().disabledTools.includes(name),
  isConnectionDisabled: (name) => get().disabledConnections.includes(name),

  initialize: (connections) => {
    const disabledTools: string[] = [];
    const disabledConnections: string[] = [];
    for (const conn of connections) {
      if (conn.disabled) disabledConnections.push(conn.name);
      for (const tool of conn.tools ?? []) {
        if (!tool.enabled) disabledTools.push(tool.name);
      }
    }
    // Deduplicate (multiple connections may expose the same tool name)
    set({
      disabledTools: [...new Set(disabledTools)],
      disabledConnections: [...new Set(disabledConnections)],
    });
  },

  toggleTool: async (name, currentlyEnabled) => {
    const { disabledTools, disabledConnections } = get();
    const next = currentlyEnabled
      ? [...disabledTools, name]
      : disabledTools.filter((n) => n !== name);
    set({ disabledTools: next, saving: true });
    try {
      await saveToolToggles(next, disabledConnections);
    } finally {
      set({ saving: false });
    }
  },

  toggleConnection: async (name, enable) => {
    const { disabledTools, disabledConnections } = get();
    const next = enable
      ? disabledConnections.filter((n) => n !== name)
      : [...disabledConnections, name];
    set({ disabledConnections: next, saving: true });
    try {
      await saveToolToggles(disabledTools, next);
      // Refresh engine dropdown so it only shows enabled data sources.
      const engines = await listEngines();
      useConversationsStore.getState().setEngines(engines);
    } finally {
      set({ saving: false });
    }
  },
}));
