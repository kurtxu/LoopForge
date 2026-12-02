package runtime

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"strings"
	"time"

	"agentflow/internal/domain"
)

// OpenAIChatMessage is one Chat Completions message. Tool calls are only set
// on assistant messages; ToolCallID is only set on tool messages.
type OpenAIChatMessage struct {
	Role       string               `json:"role"`
	Content    string               `json:"content,omitempty"`
	Name       string               `json:"name,omitempty"`
	ToolCallID string               `json:"tool_call_id,omitempty"`
	ToolCalls  []OpenAIChatToolCall `json:"tool_calls,omitempty"`
}

// OpenAIChatToolCall is one function call returned by the model.
type OpenAIChatToolCall struct {
	ID        string `json:"id"`
	Name      string `json:"name"`
	Arguments string `json:"arguments"`
}

// OpenAIChatTool is one function the model may call.
type OpenAIChatTool struct {
	Name        string          `json:"name"`
	Description string          `json:"description,omitempty"`
	Parameters  json.RawMessage `json:"parameters,omitempty"`
}

// OpenAIChatResult is one non-streaming Chat Completions choice.
type OpenAIChatResult struct {
	Message OpenAIChatMessage
	Usage   domain.TokenUsage
}

const openAIChatBodyLimit = 1 << 20

// CompleteOpenAIChat calls {baseURL}/chat/completions. client may be nil.
// Redirects are not followed. The API key is never included in errors.
func CompleteOpenAIChat(ctx context.Context, client *http.Client, baseURL, apiKey, model string, messages []OpenAIChatMessage, tools []OpenAIChatTool) (OpenAIChatResult, error) {
	endpoint, err := openAIChatEndpoint(baseURL)
	if err != nil {
		return OpenAIChatResult{}, err
	}
	model = strings.TrimSpace(model)
	apiKey = strings.TrimSpace(apiKey)
	if model == "" || apiKey == "" {
		return OpenAIChatResult{}, fmt.Errorf("OpenAI 兼容接口缺少模型或 API Key")
	}
	body := map[string]any{"model": model, "messages": openAIWireMessages(messages), "stream": false}
	if len(tools) > 0 {
		body["tools"] = openAIToolPayload(tools)
	}
	raw, err := json.Marshal(body)
	if err != nil {
		return OpenAIChatResult{}, err
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, endpoint, bytes.NewReader(raw))
	if err != nil {
		return OpenAIChatResult{}, err
	}
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("Accept", "application/json")
	req.Header.Set("Authorization", "Bearer "+apiKey)
	resp, err := openAIHTTPClient(client).Do(req)
	if err != nil {
		return OpenAIChatResult{}, fmt.Errorf("无法连接 OpenAI 兼容接口：%w", err)
	}
	defer resp.Body.Close()
	payload, err := io.ReadAll(io.LimitReader(resp.Body, openAIChatBodyLimit))
	if err != nil {
		return OpenAIChatResult{}, err
	}
	if resp.StatusCode >= 300 && resp.StatusCode < 400 {
		return OpenAIChatResult{}, fmt.Errorf("OpenAI 兼容接口返回重定向 HTTP %d，已拒绝跟随跳转", resp.StatusCode)
	}
	if resp.StatusCode == http.StatusUnauthorized || resp.StatusCode == http.StatusForbidden {
		return OpenAIChatResult{}, fmt.Errorf("OpenAI 兼容接口拒绝了 API Key（HTTP %d）：请在个人配置核对 Base URL 和 API Key", resp.StatusCode)
	}
	if resp.StatusCode != http.StatusOK {
		return OpenAIChatResult{}, fmt.Errorf("OpenAI 兼容接口返回 HTTP %d：%s", resp.StatusCode, openAIErrorText(payload))
	}
	return decodeOpenAIChat(payload)
}

func openAIChatEndpoint(baseURL string) (string, error) {
	baseURL = strings.TrimRight(strings.TrimSpace(baseURL), "/")
	if baseURL == "" || (!strings.HasPrefix(baseURL, "https://") && !strings.HasPrefix(baseURL, "http://")) {
		return "", fmt.Errorf("请填写 OpenAI 兼容接口的 Base URL")
	}
	if strings.HasSuffix(baseURL, "/chat/completions") {
		return baseURL, nil
	}
	return baseURL + "/chat/completions", nil
}

func openAIHTTPClient(client *http.Client) *http.Client {
	if client != nil {
		return client
	}
	return &http.Client{
		Timeout: 2 * time.Minute,
		CheckRedirect: func(*http.Request, []*http.Request) error {
			return http.ErrUseLastResponse
		},
	}
}

func openAIWireMessages(messages []OpenAIChatMessage) []map[string]any {
	out := make([]map[string]any, 0, len(messages))
	for _, message := range messages {
		item := map[string]any{"role": message.Role}
		if message.Content != "" || len(message.ToolCalls) == 0 {
			item["content"] = message.Content
		}
		if message.Name != "" {
			item["name"] = message.Name
		}
		if message.ToolCallID != "" {
			item["tool_call_id"] = message.ToolCallID
		}
		if len(message.ToolCalls) > 0 {
			calls := make([]map[string]any, 0, len(message.ToolCalls))
			for _, call := range message.ToolCalls {
				calls = append(calls, map[string]any{
					"id": call.ID, "type": "function",
					"function": map[string]any{"name": call.Name, "arguments": call.Arguments},
				})
			}
			item["tool_calls"] = calls
		}
		out = append(out, item)
	}
	return out
}

func openAIToolPayload(tools []OpenAIChatTool) []map[string]any {
	out := make([]map[string]any, 0, len(tools))
	for _, tool := range tools {
		params := tool.Parameters
		if len(params) == 0 {
			params = json.RawMessage(`{"type":"object","properties":{}}`)
		}
		out = append(out, map[string]any{
			"type": "function",
			"function": map[string]any{
				"name":        tool.Name,
				"description": tool.Description,
				"parameters":  json.RawMessage(params),
			},
		})
	}
	return out
}

func decodeOpenAIChat(payload []byte) (OpenAIChatResult, error) {
	var body struct {
		Error *struct {
			Message string `json:"message"`
		} `json:"error"`
		Choices []struct {
			Message struct {
				Content   any `json:"content"`
				ToolCalls []struct {
					ID       string `json:"id"`
					Function struct {
						Name      string `json:"name"`
						Arguments string `json:"arguments"`
					} `json:"function"`
				} `json:"tool_calls"`
			} `json:"message"`
		} `json:"choices"`
		Usage struct {
			PromptTokens     int64 `json:"prompt_tokens"`
			CompletionTokens int64 `json:"completion_tokens"`
			TotalTokens      int64 `json:"total_tokens"`
		} `json:"usage"`
	}
	if err := json.Unmarshal(payload, &body); err != nil {
		return OpenAIChatResult{}, fmt.Errorf("OpenAI 兼容接口返回了无法解析的内容")
	}
	if body.Error != nil && strings.TrimSpace(body.Error.Message) != "" {
		return OpenAIChatResult{}, fmt.Errorf("OpenAI 兼容接口错误：%s", truncateOpenAIText(body.Error.Message, 300))
	}
	if len(body.Choices) == 0 {
		return OpenAIChatResult{}, fmt.Errorf("OpenAI 兼容接口没有返回内容")
	}
	message := body.Choices[0].Message
	result := OpenAIChatResult{Message: OpenAIChatMessage{Role: "assistant", Content: openAITextContent(message.Content)}}
	for i, call := range message.ToolCalls {
		id := strings.TrimSpace(call.ID)
		if id == "" {
			id = fmt.Sprintf("call_%d", i+1)
		}
		result.Message.ToolCalls = append(result.Message.ToolCalls, OpenAIChatToolCall{
			ID: id, Name: strings.TrimSpace(call.Function.Name), Arguments: call.Function.Arguments,
		})
	}
	result.Usage = domain.TokenUsage{
		InputTokens: body.Usage.PromptTokens, OutputTokens: body.Usage.CompletionTokens,
		TotalTokens: body.Usage.TotalTokens, CostStatus: "unknown",
	}
	return result, nil
}

func openAITextContent(value any) string {
	switch typed := value.(type) {
	case string:
		return typed
	case []any:
		var b strings.Builder
		for _, part := range typed {
			item, _ := part.(map[string]any)
			text, _ := item["text"].(string)
			b.WriteString(text)
		}
		return b.String()
	default:
		return ""
	}
}

func openAIErrorText(payload []byte) string {
	var body struct {
		Error struct {
			Message string `json:"message"`
		} `json:"error"`
	}
	if json.Unmarshal(payload, &body) == nil && strings.TrimSpace(body.Error.Message) != "" {
		return truncateOpenAIText(body.Error.Message, 300)
	}
	return truncateOpenAIText(strings.TrimSpace(string(payload)), 300)
}

func truncateOpenAIText(text string, limit int) string {
	text = strings.TrimSpace(text)
	runes := []rune(text)
	if len(runes) <= limit {
		return text
	}
	return string(runes[:limit]) + "…"
}
