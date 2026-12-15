// Package worker is a deterministic SSE fixture. It does not run a language model.
package worker

import (
	"context"
	"crypto/sha256"
	"encoding/json"
	"fmt"
	"net/http"
	"sync"
	"time"

	"github.com/prometheus/client_golang/prometheus"
	"github.com/prometheus/client_golang/prometheus/promhttp"
	"go.opentelemetry.io/otel/trace"
)

func pause(ctx context.Context, duration time.Duration) bool {
	timer := time.NewTimer(duration)
	defer timer.Stop()
	select {
	case <-ctx.Done():
		return false
	case <-timer.C:
		return true
	}
}

func New(delay time.Duration) http.Handler {
	mux := http.NewServeMux()
	metrics := prometheus.NewRegistry()
	cached := prometheus.NewCounter(prometheus.CounterOpts{Name: "modelserve_worker_cached_tokens_total", Help: "Tokens reused by the controlled worker fixture."})
	metrics.MustRegister(cached)
	mux.Handle("GET /metrics", promhttp.HandlerFor(metrics, promhttp.HandlerOpts{}))
	cache := map[[32]byte]bool{}
	var mu sync.Mutex
	mux.HandleFunc("GET /health", func(w http.ResponseWriter, _ *http.Request) { w.WriteHeader(http.StatusOK) })
	complete := func(w http.ResponseWriter, r *http.Request) {
		var body struct {
			Model     string
			Messages  []struct{ Role, Content string }
			Prompt    json.RawMessage
			Stream    bool
			MaxTokens int `json:"max_tokens"`
			Fixture   struct {
				DelayMillis int `json:"delay_ms"`
			} `json:"fixture"`
		}
		if err := json.NewDecoder(http.MaxBytesReader(w, r.Body, 2<<20)).Decode(&body); err != nil {
			http.Error(w, "bad fixture request", 400)
			return
		}
		prompt := body.Prompt
		for _, msg := range body.Messages {
			prompt = append(prompt, []byte(msg.Content)...)
		}
		prefix := []byte{}
		if len(body.Messages) > 0 && body.Messages[0].Role == "system" {
			prefix = []byte(body.Messages[0].Content)
		}
		if len(prefix) > 256 {
			prefix = prefix[:256]
		}
		hash := sha256.Sum256(prefix)
		mu.Lock()
		hit := len(prefix) >= 64 && cache[hash]
		mu.Unlock()
		hostTime := 12*time.Millisecond + time.Duration(min(150, len(prompt)/32))*time.Millisecond
		if hit {
			hostTime = 12 * time.Millisecond
		}
		if !pause(r.Context(), hostTime+delay+time.Duration(max(0, min(body.Fixture.DelayMillis, 10000)))*time.Millisecond) {
			return
		}
		total := max(1, min(body.MaxTokens, 64))
		usage := map[string]any{"prompt_tokens": len(prompt) / 4, "completion_tokens": total,
			"total_tokens": len(prompt)/4 + total, "prompt_tokens_details": map[string]int{"cached_tokens": 0}}
		if hit {
			usage["prompt_tokens_details"] = map[string]int{"cached_tokens": len(prefix) / 4}
			cached.Add(float64(len(prefix) / 4))
		}
		w.Header().Set("X-Fixture-Trace-ID", trace.SpanContextFromContext(r.Context()).TraceID().String())
		w.Header().Set("X-ModelServe-Fixture", "true")
		if !body.Stream {
			w.Header().Set("Content-Type", "application/json")
			_ = json.NewEncoder(w).Encode(map[string]any{"model": body.Model, "choices": []any{
				map[string]any{"message": map[string]string{"content": "fixture", "role": "assistant"}}}, "usage": usage})
		} else {
			w.Header().Set("Content-Type", "text/event-stream")
			controller := http.NewResponseController(w)
			frame := func(item any) bool {
				data, _ := json.Marshal(item)
				_, err := fmt.Fprintf(w, "data: %s\n\n", data)
				return err == nil && controller.Flush() == nil
			}
			for i := 0; i < total; i++ {
				if !pause(r.Context(), 3*time.Millisecond) {
					return
				}
				if !frame(map[string]any{"choices": []any{map[string]any{
					"delta": map[string]string{"content": " x"}, "text": " x", "token_ids": []int{88}}}}) {
					return
				}
			}
			if !frame(map[string]any{"choices": []any{}, "usage": usage}) {
				return
			}
			if _, err := fmt.Fprint(w, "data: [DONE]\n\n"); err != nil {
				return
			}
			if controller.Flush() != nil {
				return
			}
		}
		if len(prefix) >= 64 {
			mu.Lock()
			if len(cache) >= 128 {
				clear(cache)
			}
			cache[hash] = true
			mu.Unlock()
		}
	}
	mux.HandleFunc("POST /v1/chat/completions", complete)
	mux.HandleFunc("POST /v1/completions", complete)
	return mux
}
