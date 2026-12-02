package runtime

import (
	"context"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
)

func TestCompleteOpenAIChatSendsBearerAndParsesTools(t *testing.T) {
	var gotAuth, gotModel, gotPath string
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		gotAuth = r.Header.Get("Authorization")
		gotPath = r.URL.Path
		body, _ := io.ReadAll(r.Body)
		if !strings.Contains(string(body), `"model":"deepseek-chat"`) || strings.Contains(string(body), "sk-secret") {
			t.Errorf("request body = %s", body)
		}
		gotModel = "deepseek-chat"
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"choices":[{"message":{"role":"assistant","content":"","tool_calls":[{"id":"c1","type":"function","function":{"name":"submit_clarification","arguments":"{\"ready\":true}"}}]}}],"usage":{"prompt_tokens":3,"completion_tokens":4,"total_tokens":7}}`))
	}))
	t.Cleanup(server.Close)

	result, err := CompleteOpenAIChat(context.Background(), server.Client(), server.URL+"/v1", "sk-secret", "deepseek-chat", []OpenAIChatMessage{{Role: "user", Content: "hi"}}, []OpenAIChatTool{{Name: "submit_clarification"}})
	if err != nil {
		t.Fatal(err)
	}
	if gotAuth != "Bearer sk-secret" || gotPath != "/v1/chat/completions" || gotModel != "deepseek-chat" {
		t.Fatalf("auth=%s path=%s model=%s", gotAuth, gotPath, gotModel)
	}
	if len(result.Message.ToolCalls) != 1 || result.Message.ToolCalls[0].Name != "submit_clarification" {
		t.Fatalf("calls = %+v", result.Message.ToolCalls)
	}
	if result.Usage.InputTokens != 3 || result.Usage.OutputTokens != 4 {
		t.Fatalf("usage = %+v", result.Usage)
	}
}

func TestCompleteOpenAIChatRejectsKeyWithoutEchoingIt(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		http.Error(w, `{"error":{"message":"bad key sk-secret"}}`, http.StatusUnauthorized)
	}))
	t.Cleanup(server.Close)
	_, err := CompleteOpenAIChat(context.Background(), server.Client(), server.URL+"/v1", "sk-secret", "m", []OpenAIChatMessage{{Role: "user", Content: "hi"}}, nil)
	if err == nil || !strings.Contains(err.Error(), "HTTP 401") || strings.Contains(err.Error(), "sk-secret") {
		t.Fatalf("err = %v", err)
	}
}
