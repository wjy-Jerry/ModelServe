package main

import (
	"context"
	"errors"
	"flag"
	"log"
	"net"
	"net/http"
	"os"
	"os/signal"
	"syscall"
	"time"

	"github.com/prometheus/client_golang/prometheus"
	"github.com/prometheus/client_golang/prometheus/promhttp"
	api "github.com/wjy-Jerry/ModelServe/kube/api/v1alpha1"
	controllers "github.com/wjy-Jerry/ModelServe/kube/internal/controller"
	"github.com/wjy-Jerry/ModelServe/kube/internal/routing"
	"github.com/wjy-Jerry/ModelServe/kube/internal/worker"
	"go.opentelemetry.io/contrib/instrumentation/net/http/otelhttp"
	"go.opentelemetry.io/otel"
	"go.opentelemetry.io/otel/exporters/otlp/otlptrace/otlptracehttp"
	"go.opentelemetry.io/otel/propagation"
	"go.opentelemetry.io/otel/sdk/resource"
	sdk "go.opentelemetry.io/otel/sdk/trace"
	semconv "go.opentelemetry.io/otel/semconv/v1.26.0"
	"k8s.io/apimachinery/pkg/runtime"
	clientscheme "k8s.io/client-go/kubernetes/scheme"
	ctrl "sigs.k8s.io/controller-runtime"
	"sigs.k8s.io/controller-runtime/pkg/cache"
	"sigs.k8s.io/controller-runtime/pkg/manager"
	"sigs.k8s.io/controller-runtime/pkg/metrics/server"
)

func client(timeout time.Duration) *http.Client {
	transport := &http.Transport{
		DialContext:  (&net.Dialer{Timeout: 2 * time.Second, KeepAlive: 30 * time.Second}).DialContext,
		MaxIdleConns: 128, MaxIdleConnsPerHost: 16, IdleConnTimeout: 45 * time.Second,
	}
	return &http.Client{Transport: otelhttp.NewTransport(transport), Timeout: timeout,
		CheckRedirect: func(*http.Request, []*http.Request) error { return http.ErrUseLastResponse }}
}

func telemetry(ctx context.Context, name string) (func(context.Context) error, error) {
	otel.SetTextMapPropagator(propagation.TraceContext{})
	if os.Getenv("OTEL_EXPORTER_OTLP_ENDPOINT") == "" && os.Getenv("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT") == "" {
		return func(context.Context) error { return nil }, nil
	}
	exporter, err := otlptracehttp.New(ctx)
	if err != nil {
		return nil, err
	}
	svc := os.Getenv("OTEL_SERVICE_NAME")
	if svc == "" {
		svc = name
	}
	provider := sdk.NewTracerProvider(sdk.WithBatcher(exporter), sdk.WithResource(
		resource.NewSchemaless(semconv.ServiceName(svc))))
	otel.SetTracerProvider(provider)
	return provider.Shutdown, nil
}

func serve(ctx context.Context, addr string, handler http.Handler) error {
	srv := &http.Server{Addr: addr, Handler: handler, ReadHeaderTimeout: 5 * time.Second, IdleTimeout: 45 * time.Second,
		MaxHeaderBytes: 64 << 10}
	closed := make(chan struct{})
	defer close(closed)
	go func() {
		select {
		case <-ctx.Done():
			timeout, cancel := context.WithTimeout(context.Background(), 5*time.Second)
			defer cancel()
			_ = srv.Shutdown(timeout)
		case <-closed:
		}
	}()
	if err := srv.ListenAndServe(); !errors.Is(err, http.ErrServerClosed) {
		return err
	}
	return nil
}

func run(ctx context.Context) error {
	flagset := flag.NewFlagSet("modelserve", flag.ContinueOnError)
	address := flagset.String("listen", ":8080", "HTTP listen address")
	namespace := flagset.String("namespace", os.Getenv("POD_NAMESPACE"), "namespace to manage")
	delay := flagset.Int("delay-ms", 0, "extra fixture latency")
	mode := "manager"
	args := os.Args[1:]
	if len(args) > 0 && (args[0] == "worker" || args[0] == "manager") {
		mode, args = args[0], args[1:]
	}
	if err := flagset.Parse(args); err != nil {
		return err
	}
	shutdown, err := telemetry(ctx, "modelserve-"+mode)
	if err != nil {
		return err
	}
	defer func() {
		done, cancel := context.WithTimeout(context.Background(), 3*time.Second)
		defer cancel()
		_ = shutdown(done)
	}()
	if mode == "worker" {
		return serve(ctx, *address, otelhttp.NewHandler(worker.New(time.Duration(*delay)*time.Millisecond), "fixture worker"))
	}
	if *namespace == "" {
		return errors.New("set the managed namespace with --namespace or POD_NAMESPACE")
	}
	scheme := runtime.NewScheme()
	if err := clientscheme.AddToScheme(scheme); err != nil {
		return err
	}
	if err := api.AddToScheme(scheme); err != nil {
		return err
	}
	config, err := ctrl.GetConfig()
	if err != nil {
		return err
	}
	mgr, err := ctrl.NewManager(config, ctrl.Options{Scheme: scheme,
		Cache:   cache.Options{DefaultNamespaces: map[string]cache.Config{*namespace: {}}},
		Metrics: server.Options{BindAddress: "0"}})
	if err != nil {
		return err
	}
	registry := routing.NewRegistry()
	models := &controllers.Models{Client: mgr.GetClient(), Scheme: scheme, Registry: registry, Probe: client(1200 * time.Millisecond)}
	if err = models.Setup(mgr); err != nil {
		return err
	}
	services := &controllers.Services{Client: mgr.GetClient(), Registry: registry}
	if err = services.Setup(mgr); err != nil {
		return err
	}
	metrics := prometheus.NewRegistry()
	router := routing.NewRouter(registry, client(0), metrics)
	mux := http.NewServeMux()
	mux.Handle("/metrics", promhttp.HandlerFor(metrics, promhttp.HandlerOpts{}))
	mux.HandleFunc("/live", func(w http.ResponseWriter, _ *http.Request) { w.WriteHeader(http.StatusOK) })
	mux.Handle("/", otelhttp.NewHandler(router, "inference router"))
	if err = mgr.Add(manager.RunnableFunc(func(ctx context.Context) error { return serve(ctx, *address, mux) })); err != nil {
		return err
	}
	return mgr.Start(ctx)
}

func main() {
	ctx, cancel := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer cancel()
	if err := run(ctx); err != nil {
		log.Fatal(err)
	}
}
