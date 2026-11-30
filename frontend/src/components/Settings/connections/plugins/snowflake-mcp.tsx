import { createMcpSsePlugin } from "../helpers";

export const snowflakeMcpPlugin = createMcpSsePlugin({
  id: "snowflake-mcp",
  serviceId: "snowflake",
  label: "通过 MCP 连接 Snowflake",
  category: "engine",
  description: "通过 Snowflake MCP 服务器连接",
  extraFields: [
    { key: "account", label: "Snowflake 账户", type: "mono", placeholder: "acct-12345" },
  ],
});
