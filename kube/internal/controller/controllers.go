package controller

import (
	"context"
	"fmt"
	"net"
	"net/http"
	"net/url"
	"reflect"
	"strconv"
	"strings"
	"time"

	api "github.com/wjy-Jerry/ModelServe/kube/api/v1alpha1"
	"github.com/wjy-Jerry/ModelServe/kube/internal/routing"
	apps "k8s.io/api/apps/v1"
	core "k8s.io/api/core/v1"
	discovery "k8s.io/api/discovery/v1"
	"k8s.io/apimachinery/pkg/api/errors"
	"k8s.io/apimachinery/pkg/api/meta"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/runtime"
	"k8s.io/apimachinery/pkg/types"
	"k8s.io/apimachinery/pkg/util/intstr"
	"k8s.io/utils/ptr"
	ctrl "sigs.k8s.io/controller-runtime"
	"sigs.k8s.io/controller-runtime/pkg/client"
	"sigs.k8s.io/controller-runtime/pkg/controller/controllerutil"
)

const modelLabel = "inference.modelserve.io/model"

func positive[T ~int | ~int32](value, fallback T) T {
	if value < 1 {
		return fallback
	}
	return value
}

func condition(old []metav1.Condition, generation int64, ready bool, reason, message string) []metav1.Condition {
	status := metav1.ConditionFalse
	if ready {
		status = metav1.ConditionTrue
	}
	meta.SetStatusCondition(&old, metav1.Condition{Type: "Ready", Status: status, ObservedGeneration: generation, Reason: reason, Message: message})
	return old
}

type Models struct {
	client.Client
	Scheme   *runtime.Scheme
	Registry *routing.Registry
	Probe    *http.Client
	scale    map[types.UID]*scaleState
}

func (r *Models) Setup(manager ctrl.Manager) error {
	r.scale = map[types.UID]*scaleState{}
	return ctrl.NewControllerManagedBy(manager).For(&api.ModelDeployment{}).
		Owns(&apps.Deployment{}).Owns(&core.Service{}).Complete(r)
}

func healthPath(model *api.ModelDeployment) string {
	if model.Spec.HealthPath == "" {
		return "/health"
	}
	return model.Spec.HealthPath
}

func probe(ctx context.Context, httpClient *http.Client, model *api.ModelDeployment) bool {
	addr, err := url.Parse(model.Spec.ExternalURL)
	if err != nil || addr.Host == "" || (addr.Scheme != "http" && addr.Scheme != "https") ||
		addr.User != nil || addr.RawQuery != "" || addr.Fragment != "" || (addr.Path != "" && addr.Path != "/") {
		return false
	}
	addr.Path = healthPath(model)
	request, err := http.NewRequestWithContext(ctx, http.MethodGet, addr.String(), nil)
	if err != nil {
		return false
	}
	response, err := httpClient.Do(request)
	if err != nil {
		return false
	}
	response.Body.Close()
	return response.StatusCode >= 200 && response.StatusCode < 300
}

func (r *Models) Reconcile(ctx context.Context, key ctrl.Request) (ctrl.Result, error) {
	model := &api.ModelDeployment{}
	if err := r.Get(ctx, key.NamespacedName, model); err != nil {
		return ctrl.Result{}, client.IgnoreNotFound(err)
	}
	previous := model.DeepCopy()
	status := &model.Status
	status.ObservedGeneration = model.Generation
	ready := false
	reason, msg := "Reconciling", "Waiting for current worker replicas"
	if model.Spec.ExternalURL != "" {
		// Retire owned workload objects if an administrator changes the mode.
		for _, item := range []client.Object{&apps.Deployment{}, &core.Service{}} {
			err := r.Get(ctx, key.NamespacedName, item)
			if err == nil && metav1.IsControlledBy(item, model) {
				if err := r.Delete(ctx, item); client.IgnoreNotFound(err) != nil {
					return ctrl.Result{}, err
				}
			} else if client.IgnoreNotFound(err) != nil {
				return ctrl.Result{}, err
			}
		}
		delete(r.scale, model.UID)
		ready = probe(ctx, r.Probe, model)
		status.DesiredReplicas, status.ReadyReplicas, status.UpdatedReplicas = 1, 0, 0
		if ready {
			status.ReadyReplicas, status.UpdatedReplicas = 1, 1
		}
		reason, msg = "Probing", "External worker readiness probe has not passed"
	} else {
		labels := map[string]string{modelLabel: model.Name}
		port := positive(model.Spec.Port, 8000)
		svc := &core.Service{ObjectMeta: metav1.ObjectMeta{Name: model.Name, Namespace: model.Namespace}}
		_, err := controllerutil.CreateOrPatch(ctx, r.Client, svc, func() error {
			if err := r.own(svc, model); err != nil {
				return err
			}
			svc.Spec.Selector = labels
			if svc.Labels == nil {
				svc.Labels = map[string]string{}
			}
			svc.Labels["modelserve-metrics"] = "true"
			svc.Spec.Ports = []core.ServicePort{{Name: "http", Port: port, Protocol: core.ProtocolTCP, TargetPort: intstr.FromInt32(port)}}
			return nil
		})
		if err != nil {
			return ctrl.Result{}, err
		}
		deployment := &apps.Deployment{ObjectMeta: metav1.ObjectMeta{Name: model.Name, Namespace: model.Namespace}}
		_, err = controllerutil.CreateOrPatch(ctx, r.Client, deployment, func() error {
			if err := r.own(deployment, model); err != nil {
				return err
			}
			replicas, err := r.replicas(ctx, model, deployment)
			if err != nil {
				return err
			}
			deployment.Spec.Replicas = ptr.To(replicas)
			deployment.Spec.Selector = &metav1.LabelSelector{MatchLabels: labels}
			surge, unavailable := intstr.FromInt(1), intstr.FromInt(0)
			if gpu := model.Spec.Resources.Limits["nvidia.com/gpu"]; gpu.Sign() > 0 {
				surge, unavailable = intstr.FromInt(0), intstr.FromInt(1)
			}
			deployment.Spec.Strategy = apps.DeploymentStrategy{Type: apps.RollingUpdateDeploymentStrategyType,
				RollingUpdate: &apps.RollingUpdateDeployment{MaxSurge: &surge, MaxUnavailable: &unavailable}}
			check := core.ProbeHandler{HTTPGet: &core.HTTPGetAction{Path: healthPath(model), Port: intstr.FromInt32(port), Scheme: core.URISchemeHTTP}}
			container := core.Container{Name: "worker", Image: model.Spec.Image, ImagePullPolicy: model.Spec.ImagePullPolicy,
				Command: model.Spec.Command, Args: model.Spec.Args, Env: model.Spec.Env, Resources: model.Spec.Resources,
				Ports:                  []core.ContainerPort{{Name: "http", ContainerPort: port, Protocol: core.ProtocolTCP}},
				TerminationMessagePath: core.TerminationMessagePathDefault, TerminationMessagePolicy: core.TerminationMessageReadFile,
				StartupProbe:   &core.Probe{ProbeHandler: check, PeriodSeconds: 2, TimeoutSeconds: 1, SuccessThreshold: 1, FailureThreshold: 150},
				ReadinessProbe: &core.Probe{ProbeHandler: check, PeriodSeconds: 2, TimeoutSeconds: 1, SuccessThreshold: 1, FailureThreshold: 1},
				LivenessProbe:  &core.Probe{ProbeHandler: check, PeriodSeconds: 10, TimeoutSeconds: 1, SuccessThreshold: 1, FailureThreshold: 3}}
			if container.ImagePullPolicy == "" {
				container.ImagePullPolicy = core.PullIfNotPresent
			}
			pod := &deployment.Spec.Template
			pod.Labels = labels
			pod.Spec.TopologySpreadConstraints = []core.TopologySpreadConstraint{{MaxSkew: 1, TopologyKey: "kubernetes.io/hostname",
				WhenUnsatisfiable: core.ScheduleAnyway, LabelSelector: &metav1.LabelSelector{MatchLabels: labels}}}
			pod.Spec.AutomountServiceAccountToken = ptr.To(false)
			pod.Spec.Volumes = nil
			if model.Spec.WeightsPVC != "" {
				pod.Spec.Volumes = []core.Volume{{Name: "weights", VolumeSource: core.VolumeSource{
					PersistentVolumeClaim: &core.PersistentVolumeClaimVolumeSource{ClaimName: model.Spec.WeightsPVC, ReadOnly: true}}}}
				container.VolumeMounts = []core.VolumeMount{{Name: "weights", MountPath: "/weights", ReadOnly: true}}
			}
			pod.Spec.Containers = []core.Container{container}
			return nil
		})
		if err != nil {
			return ctrl.Result{}, err
		}
		status.DesiredReplicas = *deployment.Spec.Replicas
		status.ReadyReplicas = deployment.Status.ReadyReplicas
		status.UpdatedReplicas = deployment.Status.UpdatedReplicas
		ready = deployment.Status.ObservedGeneration >= deployment.Generation &&
			status.ReadyReplicas >= status.DesiredReplicas && status.UpdatedReplicas >= status.DesiredReplicas
	}
	if ready {
		reason, msg = "WorkersReady", "Desired worker resources are ready"
	}
	status.Conditions = condition(status.Conditions, model.Generation, ready, reason, msg)
	if !reflect.DeepEqual(previous.Status, model.Status) {
		if err := r.Status().Patch(ctx, model, client.MergeFrom(previous)); err != nil {
			return ctrl.Result{}, err
		}
	}
	return ctrl.Result{RequeueAfter: 3 * time.Second}, nil
}

func (r *Models) own(child client.Object, model *api.ModelDeployment) error {
	if !child.GetCreationTimestamp().Time.IsZero() && !metav1.IsControlledBy(child, model) {
		return fmt.Errorf("refusing to adopt existing %T %s", child, child.GetName())
	}
	return controllerutil.SetControllerReference(model, child, r.Scheme)
}

func (r *Models) replicas(ctx context.Context, model *api.ModelDeployment, deployment *apps.Deployment) (int32, error) {
	desired := positive(model.Spec.Replicas, 1)
	service := &api.InferenceService{}
	err := r.Get(ctx, types.NamespacedName{Namespace: model.Namespace, Name: model.Name}, service)
	if client.IgnoreNotFound(err) != nil {
		return 0, err
	}
	if errors.IsNotFound(err) || service.Spec.ModelRef != model.Name || service.Spec.Autoscaling == nil {
		delete(r.scale, model.UID)
		return desired, nil
	}
	if r.scale == nil {
		r.scale = map[types.UID]*scaleState{}
	}
	s := r.scale[model.UID]
	if s == nil {
		s = &scaleState{}
		r.scale[model.UID] = s
	}
	if deployment.Spec.Replicas != nil {
		desired = *deployment.Spec.Replicas
	}
	pool := r.Registry.Get(service.Name)
	if pool == nil {
		return desired, nil
	}
	return s.decide(time.Now(), *service.Spec.Autoscaling, desired, deployment.Status.ReadyReplicas, pool.Snapshot()), nil
}

type Services struct {
	client.Client
	Registry *routing.Registry
}

func (r *Services) Setup(manager ctrl.Manager) error {
	return ctrl.NewControllerManagedBy(manager).For(&api.InferenceService{}).Complete(r)
}

func (r *Services) endpoints(ctx context.Context, model *api.ModelDeployment) ([]routing.Endpoint, error) {
	capacity := positive(model.Spec.Capacity, 4)
	if model.Spec.ExternalURL != "" {
		if meta.IsStatusConditionTrue(model.Status.Conditions, "Ready") && model.Status.ObservedGeneration == model.Generation {
			return []routing.Endpoint{{ID: string(model.UID) + "/" + strconv.FormatInt(model.Generation, 10),
				URL: model.Spec.ExternalURL, Model: model.Spec.Model, Capacity: capacity}}, nil
		}
		return nil, nil
	}
	var slices discovery.EndpointSliceList
	if err := r.List(ctx, &slices, client.InNamespace(model.Namespace),
		client.MatchingLabels{discovery.LabelServiceName: model.Name}); err != nil {
		return nil, err
	}
	result := map[string]routing.Endpoint{}
	for _, slice := range slices.Items {
		port := int32(0)
		for _, p := range slice.Ports {
			if p.Name != nil && *p.Name == "http" && p.Port != nil {
				port = *p.Port
				break
			}
		}
		if port <= 0 {
			continue
		}
		for _, e := range slice.Endpoints {
			if e.Conditions.Ready == nil || !*e.Conditions.Ready || (e.Conditions.Terminating != nil && *e.Conditions.Terminating) ||
				e.TargetRef == nil || e.TargetRef.Kind != "Pod" || e.TargetRef.UID == "" {
				continue
			}
			for _, ip := range e.Addresses {
				if net.ParseIP(ip) == nil {
					continue
				}
				id := string(e.TargetRef.UID)
				endpoint := routing.Endpoint{ID: id, URL: "http://" + net.JoinHostPort(ip, strconv.Itoa(int(port))), Model: model.Spec.Model, Capacity: capacity}
				if prev, ok := result[id]; !ok || strings.Compare(endpoint.URL, prev.URL) < 0 {
					result[id] = endpoint
				}
			}
		}
	}
	endpoints := make([]routing.Endpoint, 0, len(result))
	for _, e := range result {
		endpoints = append(endpoints, e)
	}
	return endpoints, nil
}

func (r *Services) Reconcile(ctx context.Context, key ctrl.Request) (ctrl.Result, error) {
	service := &api.InferenceService{}
	if err := r.Get(ctx, key.NamespacedName, service); err != nil {
		if errors.IsNotFound(err) {
			r.Registry.Remove(key.Name)
		}
		return ctrl.Result{}, client.IgnoreNotFound(err)
	}
	previous := service.DeepCopy()
	model := &api.ModelDeployment{}
	var targets []routing.Endpoint
	reason, msg := "NoReadyWorkers", "Waiting for ready model endpoints"
	err := r.Get(ctx, types.NamespacedName{Namespace: service.Namespace, Name: service.Spec.ModelRef}, model)
	switch {
	case errors.IsNotFound(err):
		reason, msg = "ModelMissing", "Referenced ModelDeployment was not found"
	case err != nil:
		return ctrl.Result{}, err
	default:
		targets, err = r.endpoints(ctx, model)
		if err != nil {
			return ctrl.Result{}, err
		}
	}
	policy := service.Spec.Policy
	if policy == "" {
		policy = "RoundRobin"
	}
	queue := 16
	if service.Spec.QueueLimit != nil {
		queue = *service.Spec.QueueLimit
	}
	r.Registry.Put(service.Name, routing.Config{Policy: policy, QueueLimit: queue,
		QueueTimeout:   time.Duration(positive(service.Spec.QueueTimeoutMillis, 1000)) * time.Millisecond,
		RequestTimeout: time.Duration(positive(service.Spec.RequestTimeoutMillis, 30000)) * time.Millisecond}, targets)
	service.Status.ObservedGeneration = service.Generation
	service.Status.ReadyEndpoints = int32(len(targets))
	if len(targets) > 0 {
		reason, msg = "EndpointsReady", "At least one model endpoint is ready"
	}
	service.Status.Conditions = condition(service.Status.Conditions, service.Generation, len(targets) > 0, reason, msg)
	if !reflect.DeepEqual(previous.Status, service.Status) {
		if err := r.Status().Patch(ctx, service, client.MergeFrom(previous)); err != nil {
			return ctrl.Result{}, err
		}
	}
	return ctrl.Result{RequeueAfter: 2 * time.Second}, nil
}
