package routing

import (
	"bufio"
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"strings"
	"time"

	"github.com/prometheus/client_golang/prometheus"
	"go.opentelemetry.io/otel"
	"go.opentelemetry.io/otel/attribute"
)

type Router struct {
	Registry              *Registry
	Client                *http.Client
	Requests              *prometheus.CounterVec
	TTFT, Queue, Duration *prometheus.HistogramVec
	Affinity              *prometheus.CounterVec
	Good                  *prometheus.CounterVec
}

func NewRouter(reg *Registry, client *http.Client, metrics prometheus.Registerer) *Router {
	buckets := []float64{.01, .03, .05, .1, .2, .3, .5, 1, 1.5, 3, 5, 10, 30}
	r := &Router{Registry: reg, Client: client,
		Requests: prometheus.NewCounterVec(prometheus.CounterOpts{Name: "modelserve_router_requests_total", Help: "Router request outcomes."}, []string{"policy", "result"}),
		TTFT:     prometheus.NewHistogramVec(prometheus.HistogramOpts{Name: "modelserve_router_ttft_seconds", Help: "Request arrival to first nonempty SSE text.", Buckets: buckets}, []string{"policy"}),
		Queue:    prometheus.NewHistogramVec(prometheus.HistogramOpts{Name: "modelserve_router_queue_seconds", Help: "Ingress admission and worker selection delay.", Buckets: buckets}, []string{"policy"}),
		Duration: prometheus.NewHistogramVec(prometheus.HistogramOpts{Name: "modelserve_router_duration_seconds", Help: "Arrival through stream completion or failure.", Buckets: buckets}, []string{"policy"}),
		Affinity: prometheus.NewCounterVec(prometheus.CounterOpts{Name: "modelserve_router_prefix_hint_total", Help: "Predicted worker affinity, not engine KV hits."}, []string{"matched"}),
		Good:     prometheus.NewCounterVec(prometheus.CounterOpts{Name: "modelserve_router_slo_good_total", Help: "Streams with first text within 300 ms and completion within 1500 ms."}, []string{"policy"}),
	}
	metrics.MustRegister(r.Requests, r.TTFT, r.Queue, r.Duration, r.Affinity, r.Good)
	metrics.MustRegister(prometheus.NewGaugeFunc(prometheus.GaugeOpts{Name: "modelserve_router_waiting", Help: "Waiting requests across configured aliases."}, func() float64 {
		var count int
		for _, name := range reg.Names() {
			if p := reg.Get(name); p != nil {
				count += p.Snapshot().Waiting
			}
		}
		return float64(count)
	}))
	return r
}

func fail(w http.ResponseWriter, status int, message string) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	_ = json.NewEncoder(w).Encode(map[string]any{"error": map[string]string{"message": message}})
}

func requestProfile(payload map[string]json.RawMessage) (int, []string) {
	var prompt string
	_ = json.Unmarshal(payload["prompt"], &prompt)
	var messages []struct {
		Role    string
		Content any
	}
	if json.Unmarshal(payload["messages"], &messages) == nil && len(messages) > 0 {
		if messages[0].Role == "system" {
			prompt, _ = messages[0].Content.(string)
		}
	}
	var keys []string
	// Hash byte prefixes from trusted request fields. These are scheduling hints.
	for _, n := range []int{64, 128, 256, 512, 1024, 2048} {
		if len(prompt) < n {
			break
		}
		digest := sha256.Sum256([]byte(prompt[:n]))
		keys = append(keys, hex.EncodeToString(digest[:]))
	}
	var output int
	_ = json.Unmarshal(payload["max_tokens"], &output)
	if output <= 0 {
		_ = json.Unmarshal(payload["max_completion_tokens"], &output)
	}
	if output <= 0 {
		output = 64
	}
	return (len(payload["prompt"])+len(payload["messages"]))/4 + min(output, 8192), keys
}

func (r *Router) ServeHTTP(w http.ResponseWriter, req *http.Request) {
	if req.Method == http.MethodGet && (req.URL.Path == "/health" || strings.HasPrefix(req.URL.Path, "/health/")) {
		names := r.Registry.Names()
		if name, ok := strings.CutPrefix(req.URL.Path, "/health/"); ok {
			names = []string{name}
		}
		for _, name := range names {
			if p := r.Registry.Get(name); p != nil && p.Snapshot().Ready > 0 {
				w.WriteHeader(http.StatusOK)
				return
			}
		}
		fail(w, http.StatusServiceUnavailable, "no ready model")
		return
	}
	if req.Method == http.MethodGet && req.URL.Path == "/v1/models" {
		items := []map[string]string{}
		for _, name := range r.Registry.Names() {
			if p := r.Registry.Get(name); p != nil && p.Snapshot().Ready > 0 {
				items = append(items, map[string]string{"id": name, "object": "model"})
			}
		}
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(map[string]any{"object": "list", "data": items})
		return
	}
	if req.Method != http.MethodPost || (req.URL.Path != "/v1/chat/completions" && req.URL.Path != "/v1/completions") {
		fail(w, http.StatusNotFound, "unsupported route")
		return
	}
	start := time.Now()
	body, err := io.ReadAll(http.MaxBytesReader(w, req.Body, 2<<20))
	if err != nil {
		fail(w, http.StatusRequestEntityTooLarge, "request body is too large")
		return
	}
	var payload map[string]json.RawMessage
	var alias string
	if json.Unmarshal(body, &payload) != nil || json.Unmarshal(payload["model"], &alias) != nil || alias == "" {
		fail(w, http.StatusBadRequest, "expected JSON with a model alias")
		return
	}
	pool := r.Registry.Get(alias)
	if pool == nil {
		fail(w, http.StatusNotFound, "unknown model alias")
		return
	}
	cfg := pool.Config()
	outcome := "unavailable"
	defer func() {
		r.Requests.WithLabelValues(cfg.Policy, outcome).Inc()
		r.Duration.WithLabelValues(cfg.Policy).Observe(time.Since(start).Seconds())
	}()
	ctx, span := otel.Tracer("modelserve/router").Start(req.Context(), "route inference")
	defer span.End()
	span.SetAttributes(attribute.String("modelserve.policy", cfg.Policy), attribute.String("modelserve.alias", alias))
	work, prefix := requestProfile(payload)
	admit, scheduling := otel.Tracer("modelserve/router").Start(ctx, "schedule inference")
	lease, err := pool.Acquire(admit, work, prefix)
	scheduling.End()
	if err != nil {
		if errors.Is(err, ErrQueue) || errors.Is(err, context.DeadlineExceeded) {
			outcome = "rejected"
			fail(w, http.StatusTooManyRequests, "inference admission budget exhausted")
		} else if ctx.Err() != nil {
			outcome = "cancelled"
		} else {
			fail(w, http.StatusServiceUnavailable, "no ready worker")
		}
		return
	}
	r.Queue.WithLabelValues(cfg.Policy).Observe(time.Since(start).Seconds())
	hit := "false"
	if lease.Affinity {
		hit = "true"
	}
	r.Affinity.WithLabelValues(hit).Inc()
	span.SetAttributes(attribute.Bool("modelserve.prefix_hint", lease.Affinity))
	var first time.Duration
	defer func() {
		lease.Finish(first, outcome == "ok")
		if outcome == "ok" && first > 0 && first <= 300*time.Millisecond && time.Since(start) <= 1500*time.Millisecond {
			r.Good.WithLabelValues(cfg.Policy).Inc()
		}
	}()
	ctx, cancel := context.WithTimeout(ctx, cfg.RequestTimeout)
	defer cancel()
	payload["model"], _ = json.Marshal(lease.Model)
	body, _ = json.Marshal(payload)
	upstream, err := http.NewRequestWithContext(ctx, http.MethodPost, strings.TrimRight(lease.URL, "/")+req.URL.Path, bytes.NewReader(body))
	if err != nil {
		fail(w, http.StatusBadGateway, "invalid worker URL")
		return
	}
	upstream.Header.Set("Content-Type", "application/json")
	response, err := r.Client.Do(upstream)
	if err != nil {
		switch {
		case req.Context().Err() != nil:
			outcome = "cancelled"
		case errors.Is(ctx.Err(), context.DeadlineExceeded):
			outcome = "timeout"
			fail(w, http.StatusGatewayTimeout, "worker deadline exceeded")
		default:
			outcome = "worker_error"
			fail(w, http.StatusBadGateway, "worker unavailable")
		}
		return
	}
	defer response.Body.Close()
	contentType := response.Header.Get("Content-Type")
	w.Header().Set("Content-Type", contentType)
	w.Header().Set("X-Accel-Buffering", "no")
	w.WriteHeader(response.StatusCode)
	if !strings.HasPrefix(contentType, "text/event-stream") || response.StatusCode >= 400 {
		_, err = io.Copy(w, response.Body)
		if err == nil && response.StatusCode < 400 {
			outcome = "ok"
		} else {
			outcome = "worker_error"
		}
		if req.Context().Err() != nil {
			outcome = "cancelled"
		}
		return
	}
	controller := http.NewResponseController(w)
	_ = controller.Flush()
	scanner := bufio.NewScanner(response.Body)
	scanner.Buffer(make([]byte, 16<<10), 2<<20)
	hadError := false
	for scanner.Scan() {
		line := scanner.Text()
		if event, ok := strings.CutPrefix(line, "data:"); ok {
			data := strings.TrimSpace(event)
			if data == "[DONE]" {
				if hadError {
					outcome = "worker_error"
				} else {
					outcome = "ok"
				}
				if _, err = io.WriteString(w, line+"\n\n"); err != nil {
					outcome = "cancelled"
				}
				_ = controller.Flush()
				return
			}
			var item struct {
				Error   json.RawMessage
				Choices []struct {
					Text  string
					Delta struct {
						Content   string
						ToolCalls []json.RawMessage
					}
				}
			}
			if json.Unmarshal([]byte(data), &item) == nil {
				hadError = hadError || (len(item.Error) > 0 && string(item.Error) != "null")
				for _, choice := range item.Choices {
					if first == 0 && (choice.Text != "" || choice.Delta.Content != "" || len(choice.Delta.ToolCalls) > 0) {
						first = time.Since(start)
						r.TTFT.WithLabelValues(cfg.Policy).Observe(first.Seconds())
					}
				}
			}
		}
		if _, err = io.WriteString(w, line+"\n"); err != nil {
			outcome = "cancelled"
			return
		}
		if line == "" {
			_ = controller.Flush()
		}
	}
	switch {
	case req.Context().Err() != nil:
		outcome = "cancelled"
		return
	case ctx.Err() != nil:
		outcome = "timeout"
	default:
		outcome = "worker_error"
	}
	errorEvent, _ := json.Marshal(map[string]any{"error": map[string]string{"message": outcome}})
	_, _ = io.WriteString(w, "\ndata: "+string(errorEvent)+"\n\ndata: [DONE]\n\n")
	_ = controller.Flush()
}
