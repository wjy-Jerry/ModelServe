package routing

import (
	"context"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	"github.com/prometheus/client_golang/prometheus"
)

func testCfg(policy string) Config {
	return Config{Policy: policy, QueueLimit: 1, QueueTimeout: 500 * time.Millisecond, RequestTimeout: 500 * time.Millisecond}
}
func TestPoliciesAndRemovedWarmEndpoint(t *testing.T) {
	a := Endpoint{ID: "a", Capacity: 4}
	b := Endpoint{ID: "b", Capacity: 4}
	for _, policy := range []string{"RoundRobin", "LeastOutstanding", "QueueAware", "PrefixAware"} {
		t.Run(policy, func(t *testing.T) {
			pool := NewPool()
			pool.Update(testCfg(policy), []Endpoint{a, b})
			lease, err := pool.Acquire(context.Background(), 1024, []string{"shared"})
			if err != nil || lease.ID != "a" {
				t.Fatalf("first pick: %v %v", lease, err)
			}
			second, err := pool.Acquire(context.Background(), 64, nil)
			if err != nil || second.ID != "b" {
				t.Fatalf("second pick: %v %v", second, err)
			}
			second.Finish(0, true)
			lease.Finish(time.Millisecond, true)
			if policy == "PrefixAware" {
				cached, err := pool.Acquire(context.Background(), 32, []string{"shared"})
				if err != nil || cached.ID != "a" || !cached.Affinity {
					t.Fatalf("prefix pick: %v %v", cached, err)
				}
				pool.Update(testCfg(policy), []Endpoint{b})
				removed, err := pool.Acquire(context.Background(), 32, []string{"shared"})
				if err != nil || removed.ID != "b" || removed.Affinity {
					t.Fatalf("removed pick: %v %v", removed, err)
				}
				removed.Finish(0, true)
				cached.Finish(0, false)
			}
		})
	}
}

func TestAdmissionBackpressureAndCancellation(t *testing.T) {
	p := NewPool()
	cfg := testCfg("RoundRobin")
	p.Update(cfg, []Endpoint{{ID: "only", Capacity: 1}})
	lease, err := p.Acquire(context.Background(), 1, nil)
	if err != nil {
		t.Fatal(err)
	}
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	done := make(chan error, 1)
	go func() { _, err := p.Acquire(ctx, 1, nil); done <- err }()
	until := time.Now().Add(time.Second)
	for p.Snapshot().Waiting != 1 && time.Now().Before(until) {
		time.Sleep(time.Millisecond)
	}
	if _, err := p.Acquire(context.Background(), 1, nil); !errors.Is(err, ErrQueue) {
		t.Fatalf("wanted overflow: %v", err)
	}
	cancel()
	if !errors.Is(<-done, context.Canceled) {
		t.Fatal("queued context cancellation lost")
	}
	lease.Finish(time.Millisecond, true)
	lease.Finish(time.Millisecond, true)
	if snapshot := p.Snapshot(); snapshot.Active != 0 || snapshot.Waiting != 0 {
		t.Fatalf("leaked admission: %+v", snapshot)
	}
}

func TestStreamingUsageAndCancellationPropagate(t *testing.T) {
	cancelled := make(chan struct{}, 1)
	worker := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, req *http.Request) {
		var body map[string]any
		_ = json.NewDecoder(req.Body).Decode(&body)
		if body["model"] != "engine" {
			t.Errorf("model rewrite failed: %v", body)
		}
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = io.WriteString(w, "data: {\"choices\":[{\"delta\":{\"content\":\"ok\"}}]}\n\n")
		w.(http.Flusher).Flush()
		if body["hold"] == true {
			<-req.Context().Done()
			cancelled <- struct{}{}
			return
		}
		_, _ = io.WriteString(w, "data: {\"usage\":{\"completion_tokens\":1}}\n\ndata: [DONE]\n\n")
	}))
	defer worker.Close()
	routes := NewRegistry()
	pool := routes.Put("test", testCfg("RoundRobin"), []Endpoint{{ID: "one", URL: worker.URL, Model: "engine", Capacity: 1}})
	router := httptest.NewServer(NewRouter(routes, worker.Client(), prometheus.NewRegistry()))
	defer router.Close()
	url := router.URL + "/v1/chat/completions"
	res, err := http.Post(url, "application/json", strings.NewReader(`{"model":"test","stream":true}`))
	if err != nil {
		t.Fatal(err)
	}
	output, _ := io.ReadAll(res.Body)
	res.Body.Close()
	if !strings.Contains(string(output), "completion_tokens") || !strings.Contains(string(output), "[DONE]") {
		t.Fatalf("incomplete SSE %s", output)
	}
	ctx, cancel := context.WithCancel(context.Background())
	req, _ := http.NewRequestWithContext(ctx, "POST", url, strings.NewReader(`{"model":"test","stream":true,"hold":true}`))
	res, err = http.DefaultClient.Do(req)
	if err != nil {
		t.Fatal(err)
	}
	prefix := make([]byte, 8)
	if _, err = io.ReadFull(res.Body, prefix); err != nil {
		t.Fatal(err)
	}
	cancel()
	res.Body.Close()
	select {
	case <-cancelled:
	case <-time.After(time.Second):
		t.Fatal("worker cancellation did not propagate")
	}
	until := time.Now().Add(time.Second)
	for pool.Snapshot().Active > 0 && time.Now().Before(until) {
		time.Sleep(time.Millisecond)
	}
	if pool.Snapshot().Active != 0 {
		t.Fatal("stream cancellation leaked admission")
	}
}
