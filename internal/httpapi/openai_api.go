package httpapi

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"os"
	"strings"
	"time"

	"agentflow/internal/config"
	"agentflow/internal/domain"
	"agentflow/internal/runtime"
)

const openAIToolRounds = 8

// openAIChatHTTPClient is the egress-guarded client used for the model
// endpoint. Tests replace it. MCP calls to this platform's own gateway use a
// separate client and are not sent through the model endpoint.
var openAIChatHTTPClient = func(timeout time.Duration) *http.Client {
	return approvalHTTPClientFactory(timeout)
}

// runOpenAICompatibleTurn answers a text platform task through Chat
// Completions. Native sessions may call the session MCP gateway. Coding SOP
// nodes and frontend preview builds stay on CLI executors.
func runOpenAICompatibleTurn(ctx context.Context, req assistantCLIRequest, user domain.User, onEvent func(assistantStreamEvent), model string) (string, string, error) {
	key, baseURL := assistantEngineCredential(user, assistantEngineOpenAI)
	if key == "" || baseURL == "" {
		return "", "", fmt.Errorf("请先在个人配置中配置 OpenAI 兼容接口的 Base URL 和 API Key 后再使用该模型")
	}
	model, err := openAIConcreteModel(ctx, user, model, key, baseURL)
	if err != nil {
		return "", "", err
	}
	sessionID := strings.TrimSpace(req.SessionID)
	if sessionID == "" {
		sessionID = newAssistantSessionID()
	}
	messages := openAIPromptMessages(req.SystemPrompt, req.Prompt)
	tools, endpoints, err := openAISessionTools(ctx, req)
	if err != nil {
		return "", "", err
	}
	client := openAIChatHTTPClient(2 * time.Minute)
	var usage domain.TokenUsage
	var final string
	for round := 0; round < openAIToolRounds; round++ {
		if err := ctx.Err(); err != nil {
			return "", sessionID, err
		}
		result, err := runtime.CompleteOpenAIChat(ctx, client, baseURL, key, model, messages, tools)
		if err != nil {
			return "", sessionID, err
		}
		usage.InputTokens += result.Usage.InputTokens
		usage.OutputTokens += result.Usage.OutputTokens
		usage.TotalTokens += result.Usage.TotalTokens
		final = strings.TrimSpace(result.Message.Content)
		if len(result.Message.ToolCalls) == 0 {
			if onEvent != nil && final != "" {
				onEvent(assistantStreamEvent{Kind: "text", Text: final})
			}
			break
		}
		messages = append(messages, result.Message)
		for _, call := range result.Message.ToolCalls {
			if onEvent != nil {
				onEvent(assistantStreamEvent{Kind: "tool", Tool: call.Name, Text: "正在调用 " + call.Name})
			}
			output, callErr := openAICallTool(ctx, endpoints, call)
			if callErr != nil {
				output = callErr.Error()
			}
			messages = append(messages, runtime.OpenAIChatMessage{Role: "tool", Name: call.Name, ToolCallID: call.ID, Content: output})
		}
	}
	if req.OnUsage != nil && (usage.InputTokens > 0 || usage.OutputTokens > 0) {
		usage.CostStatus = "unknown"
		req.OnUsage(usage)
	}
	if strings.TrimSpace(final) == "" && len(tools) == 0 {
		return "", sessionID, fmt.Errorf("OpenAI 兼容接口没有返回内容")
	}
	return final, sessionID, nil
}

func openAIConcreteModel(ctx context.Context, user domain.User, model, key, baseURL string) (string, error) {
	model = strings.TrimSpace(model)
	if model != "" && model != assistantDefaultModel && assistantValidEngineModel(model) {
		return model, nil
	}
	if saved := assistantSavedModels(user, assistantEngineOpenAI); len(saved) > 0 {
		return saved[0].ID, nil
	}
	discovered := cachedAssistantEngineDiscovery(ctx, "", key, baseURL)
	for _, item := range discovered {
		if assistantValidEngineModel(item.ID) && item.ID != assistantDefaultModel {
			return item.ID, nil
		}
	}
	return "", fmt.Errorf("请在个人配置中为 OpenAI 兼容接口添加模型，或在请求里指定模型 ID")
}

func openAIPromptMessages(system, prompt string) []runtime.OpenAIChatMessage {
	var messages []runtime.OpenAIChatMessage
	if text := strings.TrimSpace(system); text != "" {
		messages = append(messages, runtime.OpenAIChatMessage{Role: "system", Content: text})
	}
	messages = append(messages, runtime.OpenAIChatMessage{Role: "user", Content: prompt})
	return messages
}

func openAISessionTools(ctx context.Context, req assistantCLIRequest) ([]runtime.OpenAIChatTool, map[string]string, error) {
	if !req.Native || req.ReviewOnly || strings.TrimSpace(req.MCPConfig) == "" {
		return nil, nil, nil
	}
	raw, err := readFileLimited(req.MCPConfig)
	if err != nil {
		return nil, nil, err
	}
	var doc struct {
		MCPServers map[string]struct {
			URL string `json:"url"`
		} `json:"mcpServers"`
	}
	if err := json.Unmarshal(raw, &doc); err != nil {
		return nil, nil, fmt.Errorf("无法读取会话工具配置")
	}
	endpoints := map[string]string{}
	var tools []runtime.OpenAIChatTool
	for _, server := range doc.MCPServers {
		endpoint := strings.TrimSpace(server.URL)
		if !openAIToolURLAllowed(endpoint) {
			continue
		}
		listed, err := openAIListTools(ctx, endpoint)
		if err != nil {
			return nil, nil, err
		}
		for _, tool := range listed {
			if !openAIToolName(tool.Name) {
				continue
			}
			endpoints[tool.Name] = endpoint
			tools = append(tools, tool)
		}
	}
	return tools, endpoints, nil
}

func readFileLimited(path string) ([]byte, error) {
	file, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer file.Close()
	return io.ReadAll(io.LimitReader(file, 1<<20))
}

func openAIToolURLAllowed(raw string) bool {
	parsed, err := url.Parse(raw)
	if err != nil || (parsed.Scheme != "http" && parsed.Scheme != "https") || parsed.Host == "" {
		return false
	}
	host := parsed.Hostname()
	if host == "localhost" || host == "127.0.0.1" || host == "::1" {
		return true
	}
	gateway, err := url.Parse(config.Current().AgentToolGateway)
	return err == nil && strings.EqualFold(gateway.Host, parsed.Host)
}

func openAIToolName(name string) bool {
	if name == "" || len(name) > 64 {
		return false
	}
	for _, r := range name {
		switch {
		case r >= 'a' && r <= 'z', r >= 'A' && r <= 'Z', r >= '0' && r <= '9', r == '_', r == '-':
		default:
			return false
		}
	}
	return true
}

type openAIListedTool struct {
	Name        string          `json:"name"`
	Description string          `json:"description"`
	InputSchema json.RawMessage `json:"inputSchema"`
}

func openAIListTools(ctx context.Context, endpoint string) ([]runtime.OpenAIChatTool, error) {
	var response struct {
		Result struct {
			Tools []openAIListedTool `json:"tools"`
		} `json:"result"`
		Error *struct {
			Message string `json:"message"`
		} `json:"error"`
	}
	if err := openAIMCPContext(ctx, endpoint, "tools/list", nil, &response); err != nil {
		return nil, err
	}
	if response.Error != nil {
		return nil, fmt.Errorf("读取工具列表失败：%s", response.Error.Message)
	}
	out := make([]runtime.OpenAIChatTool, 0, len(response.Result.Tools))
	for _, tool := range response.Result.Tools {
		out = append(out, runtime.OpenAIChatTool{Name: tool.Name, Description: tool.Description, Parameters: tool.InputSchema})
	}
	return out, nil
}

func openAICallTool(ctx context.Context, endpoints map[string]string, call runtime.OpenAIChatToolCall) (string, error) {
	endpoint, ok := endpoints[call.Name]
	if !ok {
		return "", fmt.Errorf("没有名为 %s 的工具", call.Name)
	}
	var arguments any
	raw := strings.TrimSpace(call.Arguments)
	if raw == "" {
		arguments = map[string]any{}
	} else if err := json.Unmarshal([]byte(raw), &arguments); err != nil {
		return "", fmt.Errorf("工具参数不是 JSON")
	}
	var response struct {
		Result json.RawMessage `json:"result"`
		Error  *struct {
			Message string `json:"message"`
		} `json:"error"`
	}
	params := map[string]any{"name": call.Name, "arguments": arguments}
	if err := openAIMCPContext(ctx, endpoint, "tools/call", params, &response); err != nil {
		return "", err
	}
	if response.Error != nil {
		return "", fmt.Errorf("%s", response.Error.Message)
	}
	text := strings.TrimSpace(string(response.Result))
	runes := []rune(text)
	if len(runes) > 12000 {
		text = string(runes[:12000]) + "…"
	}
	if text == "" {
		text = "{}"
	}
	return text, nil
}

func openAIMCPContext(ctx context.Context, endpoint, method string, params any, out any) error {
	body := map[string]any{"jsonrpc": "2.0", "id": 1, "method": method}
	if params != nil {
		body["params"] = params
	}
	raw, err := json.Marshal(body)
	if err != nil {
		return err
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, endpoint, bytes.NewReader(raw))
	if err != nil {
		return err
	}
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("Accept", "application/json")
	client := &http.Client{Timeout: 30 * time.Second, CheckRedirect: func(*http.Request, []*http.Request) error {
		return http.ErrUseLastResponse
	}}
	resp, err := client.Do(req)
	if err != nil {
		return fmt.Errorf("调用会话工具失败：%w", err)
	}
	defer resp.Body.Close()
	payload, err := io.ReadAll(io.LimitReader(resp.Body, 1<<20))
	if err != nil {
		return err
	}
	if resp.StatusCode != http.StatusOK {
		return fmt.Errorf("会话工具返回 HTTP %d", resp.StatusCode)
	}
	if out == nil {
		return nil
	}
	return json.Unmarshal(payload, out)
}
