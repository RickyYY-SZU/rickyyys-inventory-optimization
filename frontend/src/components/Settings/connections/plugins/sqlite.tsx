import { SimpleFormShell } from "../SimpleFormShell";
import type { ConnectionPlugin, NewConnectionPayload } from "../types";

const FIELDS = [
  { key: "database", label: "数据库文件路径", type: "mono" as const,
    placeholder: "/absolute/path/to/database.db", required: true },
];

export const sqlitePlugin: ConnectionPlugin = {
  id: "sqlite",
  serviceId: "sqlite",
  label: "SQLite",
  category: "engine",
  transport: "native",
  description: "连接本地 SQLite 数据库文件",
  Form: ({ onDone, onCancel }) => (
    <SimpleFormShell
      fields={FIELDS}
      onCancel={onCancel}
      onDone={(payload: NewConnectionPayload) =>
        onDone({ ...payload, config: { dialect: "sqlite", ...payload.config } })
      }
    />
  ),
};
