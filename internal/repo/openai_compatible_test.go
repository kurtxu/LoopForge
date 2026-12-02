package repo

import (
	"encoding/json"
	"strings"
	"testing"

	"agentflow/internal/domain"
)

func TestOpenAICompatibleCredentialRoundTripAndScrub(t *testing.T) {
	store, err := OpenTest()
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(store.Close)
	if err := store.PutUser(domain.User{LoginName: "openai-user", ChineseName: "接口"}); err != nil {
		t.Fatal(err)
	}
	user, ok := store.UserByLoginName("openai-user")
	if !ok {
		t.Fatal("user missing")
	}
	base := "https://api.deepseek.com/v1"
	label := "DeepSeek"
	models := []domain.CLIModel{{ID: "deepseek-chat", Name: "DeepSeek Chat"}}
	saved, err := store.UpdateUserCredentials(user.ID, UserCredentialUpdate{OpenAICompatible: &OpenAICompatibleUpdate{
		APIKey: "sk-secret-value", BaseURL: &base, Label: &label, Models: &models,
	}})
	if err != nil {
		t.Fatal(err)
	}
	if saved.OpenAICompatible.APIKey != "sk-secret-value" || saved.OpenAICompatible.BaseURL != base || saved.OpenAICompatible.Label != label || saved.OpenAICompatible.Models[0].ID != "deepseek-chat" {
		t.Fatalf("stored = %+v", saved.OpenAICompatible)
	}
	if !saved.HasExecutorCredential(domain.OpenAIAPIKind) {
		t.Fatal("configured endpoint was not recognized")
	}
	reloaded, ok := store.User(user.ID)
	if !ok || reloaded.OpenAICompatible.APIKey != "sk-secret-value" {
		t.Fatalf("reloaded = %+v ok=%v", reloaded.OpenAICompatible, ok)
	}
	public := domain.PublicUser(reloaded)
	raw, err := json.Marshal(public)
	if err != nil {
		t.Fatal(err)
	}
	if strings.Contains(string(raw), "sk-secret-value") || !public.OpenAICompatible.APIKeyConfigured || public.OpenAICompatible.APIKey != "" {
		t.Fatalf("public credential leaked or dropped the configured flag: %s", raw)
	}
	if public.OpenAICompatible.BaseURL != base || public.OpenAICompatible.Label != label {
		t.Fatalf("public metadata = %+v", public.OpenAICompatible)
	}
	cleared, err := store.UpdateUserCredentials(user.ID, UserCredentialUpdate{OpenAICompatible: &OpenAICompatibleUpdate{APIKeyClear: true}})
	if err != nil {
		t.Fatal(err)
	}
	if cleared.HasExecutorCredential(domain.OpenAIAPIKind) || cleared.OpenAICompatible.BaseURL != "" || cleared.OpenAICompatible.APIKey != "" {
		t.Fatalf("clear left %+v", cleared.OpenAICompatible)
	}
}

func TestOpenAICompatibleRequiresBaseURL(t *testing.T) {
	store, err := OpenTest()
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(store.Close)
	if err := store.PutUser(domain.User{LoginName: "openai-missing-url"}); err != nil {
		t.Fatal(err)
	}
	user, _ := store.UserByLoginName("openai-missing-url")
	_, err = store.UpdateUserCredentials(user.ID, UserCredentialUpdate{OpenAICompatible: &OpenAICompatibleUpdate{APIKey: "sk-only"}})
	if err == nil || !strings.Contains(err.Error(), "Base URL") {
		t.Fatalf("err = %v", err)
	}
}

func TestCodeBuddyCredentialStillRoundTrips(t *testing.T) {
	store, err := OpenTest()
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(store.Close)
	if err := store.PutUser(domain.User{LoginName: "codebuddy-user"}); err != nil {
		t.Fatal(err)
	}
	user, _ := store.UserByLoginName("codebuddy-user")
	saved, err := store.UpdateUserCredentials(user.ID, UserCredentialUpdate{CodeBuddyAPIKey: "ck_legacy"})
	if err != nil {
		t.Fatal(err)
	}
	if saved.CodeBuddyAPIKey != "ck_legacy" || saved.HasExecutorCredential(domain.OpenAIAPIKind) {
		t.Fatalf("codebuddy user = %+v", saved)
	}
	public := domain.PublicUser(saved)
	raw, _ := json.Marshal(public)
	if strings.Contains(string(raw), "ck_legacy") || !public.CodeBuddyAPIKeyConfigured {
		t.Fatalf("codebuddy scrub = %s", raw)
	}
}
