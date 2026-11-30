import type { ConnectionPlugin } from "../types";
import { GenericMcpForm } from "../GenericMcpForm";

export const customMcpEnginePlugin: ConnectionPlugin = {
  id: "mcp-custom-engine",
  serviceId: "mcp-custom",
  label: "自定义 MCP 服务器",
  category: "engine",
  transport: "mcp-stdio",
  description: "连接任意兼容 MCP 的数据源",
  Form: GenericMcpForm,
};
