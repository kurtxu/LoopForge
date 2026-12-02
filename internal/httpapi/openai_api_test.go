package httpapi

import (
	"context"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"agentflow/internal/domain"
)

func TestFeatureModelUsesOpenAICompatibleWhenItIsTheOnlyCredential(t *testing.T) {
	user := domain.User{OpenAICompatible: domain.OpenAICompatibleCredential{
		APIKey: "sk-test", BaseURL: "https://api.example/v1",
		Models: []domain.CLIModel{{ID: "deepseek-chat"}},
	}}
	got, err := resolveFeatureModel(user, "")
	if err != nil || got != "openai-api:deepseek-chat" {
		t.Fatalf("default = %q %v", got, err)
	}
	got, err = resolveFeatureModel(user, "openai-api:other-model")
	if err != nil || got != "openai-api:other-model" {
		t.Fatalf("explicit = %q %v", got, err)
	}
	codeBuddy := user
	codeBuddy.CodeBuddyAPIKey = "ck_user"
	got, err = resolveFeatureModel(codeBuddy, "")
	if err != nil || !strings.HasPrefix(got, "codebuddy:") {
		t.Fatalf("codebuddy user default = %q %v", got, err)
	}
	if _, err := resolveFeatureModel(domain.User{}, "openai-api:m"); err == nil || strings.Contains(err.Error(), "CodeBuddy") {
		t.Fatalf("missing endpoint error = %v", err)
	}
}

func TestRunAssistantCLIOpenAICompatibleReviewAndTools(t *testing.T) {
	var calls int
	var sawModel, sawAuth bool
	mux := http.NewServeMux()
	mux.HandleFunc("/v1/chat/completions", func(w http.ResponseWriter, r *http.Request) {
		calls++
		if r.Header.Get("Authorization") == "Bearer sk-test" {
			sawAuth = true
		}
		var body struct {
			Model string `json:"model"`
		}
		_ = json.NewDecoder(r.Body).Decode(&body)
		if body.Model == "deepseek-chat" {
			sawModel = true
		}
		w.Header().Set("Content-Type", "application/json")
		if calls == 1 && strings.Contains(r.URL.Path, "chat/completions") {
			_, _ = io.WriteString(w, `{"choices":[{"message":{"role":"assistant","content":null,"tool_calls":[{"id":"c1","type":"function","function":{"name":"submit_clarification","arguments":"{\"summary\":\"范围清楚\",\"ready\":true}"}}]}}],"usage":{"prompt_tokens":2,"completion_tokens":3}}`)
			return
		}
		_, _ = io.WriteString(w, `{"choices":[{"message":{"role":"assistant","content":"已提交澄清"}}],"usage":{"prompt_tokens":1,"completion_tokens":1}}`)
	})
	var toolCalls []string
	mux.HandleFunc("/mcp", func(w http.ResponseWriter, r *http.Request) {
		var req struct {
			Method string `json:"method"`
			Params struct {
				Name string `json:"name"`
			} `json:"params"`
		}
		_ = json.NewDecoder(r.Body).Decode(&req)
		w.Header().Set("Content-Type", "application/json")
		if req.Method == "tools/list" {
			_, _ = io.WriteString(w, `{"jsonrpc":"2.0","id":1,"result":{"tools":[{"name":"submit_clarification","description":"submit","inputSchema":{"type":"object"}}]}}`)
			return
		}
		toolCalls = append(toolCalls, req.Params.Name)
		_, _ = io.WriteString(w, `{"jsonrpc":"2.0","id":1,"result":{"content":[{"type":"text","text":"ok"}]}}`)
	})
	server := httptest.NewServer(mux)
	t.Cleanup(server.Close)
	previous := openAIChatHTTPClient
	openAIChatHTTPClient = func(time.Duration) *http.Client { return server.Client() }
	t.Cleanup(func() { openAIChatHTTPClient = previous })

	user := domain.User{ID: 7, OpenAICompatible: domain.OpenAICompatibleCredential{APIKey: "sk-test", BaseURL: server.URL + "/v1", Models: []domain.CLIModel{{ID: "deepseek-chat"}}}}
	text, _, err := runAssistantCLI(context.Background(), assistantCLIRequest{
		Model: "openai-api:deepseek-chat", Prompt: "澄清需求", SystemPrompt: "只澄清", ReviewOnly: true,
	}, user, nil)
	if err != nil || text != "已提交澄清" || !sawAuth || !sawModel {
		t.Fatalf("review text=%q err=%v auth=%v model=%v", text, err, sawAuth, sawModel)
	}

	config := filepath.Join(t.TempDir(), "mcp.json")
	if err := os.WriteFile(config, []byte(`{"mcpServers":{"agentflow_session":{"type":"http","url":"`+server.URL+`/mcp"}}}`), 0o600); err != nil {
		t.Fatal(err)
	}
	calls = 0
	text, _, err = runAssistantCLI(context.Background(), assistantCLIRequest{
		Model: "openai-api:deepseek-chat", Prompt: "继续", Native: true, MCPConfig: config,
	}, user, nil)
	if err != nil || text != "已提交澄清" || len(toolCalls) != 1 || toolCalls[0] != "submit_clarification" {
		t.Fatalf("tool text=%q err=%v calls=%v", text, err, toolCalls)
	}
}

func TestRunAssistantCLIOpenAICompatibleDoesNotAskForCodeBuddy(t *testing.T) {
	_, _, err := runAssistantCLI(context.Background(), assistantCLIRequest{Model: "openai-api:m", Prompt: "hi", ReviewOnly: true}, domain.User{CodexAPIKey: "other"}, nil)
	if err == nil || strings.Contains(err.Error(), "CodeBuddy") || !strings.Contains(err.Error(), "OpenAI 兼容接口") {
		t.Fatalf("err = %v", err)
	}
}
