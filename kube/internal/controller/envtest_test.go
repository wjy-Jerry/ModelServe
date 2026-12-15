package controller

import (
	"context"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"testing"

	api "github.com/wjy-Jerry/ModelServe/kube/api/v1alpha1"
	"github.com/wjy-Jerry/ModelServe/kube/internal/routing"
	apps "k8s.io/api/apps/v1"
	core "k8s.io/api/core/v1"
	discovery "k8s.io/api/discovery/v1"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/runtime"
	"k8s.io/apimachinery/pkg/types"
	clientscheme "k8s.io/client-go/kubernetes/scheme"
	"k8s.io/utils/ptr"
	ctrl "sigs.k8s.io/controller-runtime"
	"sigs.k8s.io/controller-runtime/pkg/client"
	"sigs.k8s.io/controller-runtime/pkg/envtest"
)

func TestRealAPIReconcilesRolloutAndEndpointReadiness(t *testing.T) {
	assets := os.Getenv("KUBEBUILDER_ASSETS")
	if assets == "" {
		t.Skip("set KUBEBUILDER_ASSETS to the Kubebuilder API server and etcd")
	}
	lab := envtest.Environment{BinaryAssetsDirectory: assets,
		CRDDirectoryPaths:     []string{filepath.Join("..", "..", "helm", "modelserve", "crds")},
		ErrorIfCRDPathMissing: true}
	config, err := lab.Start()
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := lab.Stop(); err != nil {
			t.Error(err)
		}
	})
	scheme := runtime.NewScheme()
	_ = clientscheme.AddToScheme(scheme)
	_ = api.AddToScheme(scheme)
	c, err := client.New(config, client.Options{Scheme: scheme})
	if err != nil {
		t.Fatal(err)
	}
	ctx := context.Background()
	must := func(err error) {
		t.Helper()
		if err != nil {
			t.Fatal(err)
		}
	}
	meta := metav1.ObjectMeta{Name: "fixture", Namespace: "default"}
	key := ctrl.Request{NamespacedName: types.NamespacedName{Namespace: "default", Name: "fixture"}}
	model := &api.ModelDeployment{ObjectMeta: meta, Spec: api.ModelDeploymentSpec{Image: "fixture:v1", Model: "fixture", Replicas: 2}}
	must(c.Create(ctx, model))
	duplicateMode := &api.ModelDeployment{ObjectMeta: metav1.ObjectMeta{Name: "invalid", Namespace: "default"},
		Spec: api.ModelDeploymentSpec{Image: "fixture:v1", ExternalURL: "http://example.test", Model: "fixture"}}
	if c.Create(ctx, duplicateMode) == nil {
		t.Fatal("mutually exclusive worker modes were accepted")
	}
	registry := routing.NewRegistry()
	models := &Models{Client: c, Scheme: scheme, Registry: registry, Probe: http.DefaultClient}
	_, err = models.Reconcile(ctx, key)
	must(err)
	d := &apps.Deployment{}
	must(c.Get(ctx, key.NamespacedName, d))
	if !metav1.IsControlledBy(d, model) || *d.Spec.Replicas != 2 {
		t.Fatal("owned worker deployment did not converge")
	}
	generation := d.Generation
	_, err = models.Reconcile(ctx, key)
	must(err)
	must(c.Get(ctx, key.NamespacedName, d))
	if d.Generation != generation {
		t.Fatal("unchanged model triggered a rollout")
	}
	must(c.Get(ctx, key.NamespacedName, model))
	model.Spec.Image = "fixture:v2"
	must(c.Update(ctx, model))
	_, err = models.Reconcile(ctx, key)
	must(err)
	must(c.Get(ctx, key.NamespacedName, d))
	if d.Generation <= generation || d.Spec.Template.Spec.Containers[0].Image != "fixture:v2" {
		t.Fatal("image update failed to start rollout")
	}
	service := &api.InferenceService{ObjectMeta: meta, Spec: api.InferenceServiceSpec{ModelRef: "fixture", Policy: "PrefixAware"}}
	must(c.Create(ctx, service))
	slice := &discovery.EndpointSlice{ObjectMeta: metav1.ObjectMeta{Name: "fixture-slice", Namespace: "default",
		Labels: map[string]string{discovery.LabelServiceName: "fixture"}}, AddressType: discovery.AddressTypeIPv4,
		Ports: []discovery.EndpointPort{{Name: ptr.To("http"), Port: ptr.To(int32(8000))}},
		Endpoints: []discovery.Endpoint{
			{Addresses: []string{"10.0.0.1"}, TargetRef: &core.ObjectReference{Kind: "Pod", UID: "alive"}, Conditions: discovery.EndpointConditions{Ready: ptr.To(true)}},
			{Addresses: []string{"10.0.0.2"}, TargetRef: &core.ObjectReference{Kind: "Pod", UID: "draining"}, Conditions: discovery.EndpointConditions{Ready: ptr.To(true), Terminating: ptr.To(true)}},
			{Addresses: []string{"10.0.0.3"}, TargetRef: &core.ObjectReference{Kind: "Pod", UID: "unready"}, Conditions: discovery.EndpointConditions{Ready: ptr.To(false)}},
		}}
	must(c.Create(ctx, slice))
	services := &Services{Client: c, Registry: registry}
	_, err = services.Reconcile(ctx, key)
	must(err)
	must(c.Get(ctx, key.NamespacedName, service))
	if service.Status.ReadyEndpoints != 1 {
		t.Fatalf("unexpected eligible endpoints: %+v", service.Status)
	}
	lease, err := registry.Get(service.Name).Acquire(ctx, 1, nil)
	must(err)
	if lease.ID != "alive" {
		t.Fatal("routed to an ineligible endpoint")
	}
	lease.Finish(0, true)
	must(c.Delete(ctx, service))
	_, err = services.Reconcile(ctx, key)
	must(err)
	if registry.Get(service.Name) != nil {
		t.Fatal("removed alias is still routable")
	}
	worker := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/health" {
			t.Error("wrong probe path")
		}
		w.WriteHeader(http.StatusOK)
	}))
	defer worker.Close()
	external := &api.ModelDeployment{ObjectMeta: metav1.ObjectMeta{Name: "external", Namespace: "default"},
		Spec: api.ModelDeploymentSpec{ExternalURL: worker.URL, Model: "qwen"}}
	must(c.Create(ctx, external))
	externalKey := ctrl.Request{NamespacedName: client.ObjectKeyFromObject(external)}
	_, err = models.Reconcile(ctx, externalKey)
	must(err)
	must(c.Get(ctx, externalKey.NamespacedName, external))
	if external.Status.ReadyReplicas != 1 {
		t.Fatal("external probe did not make worker available")
	}
}
