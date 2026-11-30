import type { ConversationDetail, ConversationSummary, Engine } from "@/types";

const BASE = "/api";

export async function listConversations(): Promise<ConversationSummary[]> {
  const res = await fetch(`${BASE}/conversations`);
  if (!res.ok) throw new Error("获取对话列表失败");
  return res.json();
}

export async function createConversation(
  engine_name: string,
  title = "新对话"
): Promise<ConversationSummary> {
  const res = await fetch(`${BASE}/conversations`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ title, engine_name }),
  });
  if (!res.ok) throw new Error("创建对话失败");
  return res.json();
}

export async function getConversation(id: string): Promise<ConversationDetail> {
  const res = await fetch(`${BASE}/conversations/${id}`);
  if (!res.ok) throw new Error("获取对话失败");
  return res.json();
}

export async function deleteConversation(id: string): Promise<void> {
  const res = await fetch(`${BASE}/conversations/${id}`, { method: "DELETE" });
  if (!res.ok) throw new Error("删除对话失败");
}

export async function generateTitle(
  id: string
): Promise<{ title: string; updated: boolean }> {
  const res = await fetch(`${BASE}/conversations/${id}/generate-title`, {
    method: "POST",
  });
  if (!res.ok) throw new Error("生成标题失败");
  return res.json();
}

export async function listEngines(): Promise<Engine[]> {
  const res = await fetch(`${BASE}/engines`);
  if (!res.ok) throw new Error("获取数据源列表失败");
  return res.json();
}

export interface ContextQuality {
  score: number;
  label: string;
  breakdown: Record<string, number>;
}

export async function getContextQuality(conversationId: string): Promise<ContextQuality> {
  const res = await fetch(`${BASE}/conversations/${conversationId}/quality`);
  if (!res.ok) throw new Error("获取上下文质量失败");
  return res.json();
}
