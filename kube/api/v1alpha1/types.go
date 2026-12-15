package v1alpha1

import (
	corev1 "k8s.io/api/core/v1"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/runtime/schema"
	"sigs.k8s.io/controller-runtime/pkg/scheme"
)

var GroupVersion = schema.GroupVersion{Group: "inference.modelserve.io", Version: "v1alpha1"}
var builder = &scheme.Builder{GroupVersion: GroupVersion}
var AddToScheme = builder.AddToScheme

func init() {
	builder.Register(&ModelDeployment{}, &ModelDeploymentList{}, &InferenceService{}, &InferenceServiceList{})
}

// +kubebuilder:object:root=true
// +kubebuilder:subresource:status
// +kubebuilder:printcolumn:name="Ready",type=integer,JSONPath=".status.readyReplicas"
type ModelDeployment struct {
	metav1.TypeMeta   `json:",inline"`
	metav1.ObjectMeta `json:"metadata,omitempty"`
	Spec              ModelDeploymentSpec   `json:"spec"`
	Status            ModelDeploymentStatus `json:"status,omitempty"`
}

// +kubebuilder:object:root=true
type ModelDeploymentList struct {
	metav1.TypeMeta `json:",inline"`
	metav1.ListMeta `json:"metadata,omitempty"`
	Items           []ModelDeployment `json:"items"`
}

// +kubebuilder:validation:XValidation:rule="(has(self.image) && size(self.image) > 0) != (has(self.externalURL) && size(self.externalURL) > 0)",message="Choose image or externalURL"
type ModelDeploymentSpec struct {
	Model string `json:"model"`
	Image string `json:"image,omitempty"`
	// +kubebuilder:validation:Pattern="^https?://"
	ExternalURL string `json:"externalURL,omitempty"`
	// +kubebuilder:default=1
	// +kubebuilder:validation:Minimum=1
	// +kubebuilder:validation:Maximum=32
	Replicas int32 `json:"replicas,omitempty"`
	// +kubebuilder:default=8000
	// +kubebuilder:validation:Minimum=1
	// +kubebuilder:validation:Maximum=65535
	Port int32 `json:"port,omitempty"`
	// +kubebuilder:default="/health"
	// +kubebuilder:validation:Pattern="^/[a-zA-Z0-9/_-]*$"
	HealthPath string `json:"healthPath,omitempty"`
	// +kubebuilder:default=4
	// +kubebuilder:validation:Minimum=1
	// +kubebuilder:validation:Maximum=256
	Capacity   int                         `json:"capacity,omitempty"`
	Command    []string                    `json:"command,omitempty"`
	Args       []string                    `json:"args,omitempty"`
	Env        []corev1.EnvVar             `json:"env,omitempty"`
	Resources  corev1.ResourceRequirements `json:"resources,omitempty"`
	WeightsPVC string                      `json:"weightsPVC,omitempty"`
	// +kubebuilder:validation:Enum=Always;IfNotPresent;Never
	ImagePullPolicy corev1.PullPolicy `json:"imagePullPolicy,omitempty"`
}

type ModelDeploymentStatus struct {
	ObservedGeneration int64              `json:"observedGeneration,omitempty"`
	DesiredReplicas    int32              `json:"desiredReplicas,omitempty"`
	ReadyReplicas      int32              `json:"readyReplicas,omitempty"`
	UpdatedReplicas    int32              `json:"updatedReplicas,omitempty"`
	Conditions         []metav1.Condition `json:"conditions,omitempty"`
}

// +kubebuilder:object:root=true
// +kubebuilder:subresource:status
type InferenceService struct {
	metav1.TypeMeta   `json:",inline"`
	metav1.ObjectMeta `json:"metadata,omitempty"`
	Spec              InferenceServiceSpec   `json:"spec"`
	Status            InferenceServiceStatus `json:"status,omitempty"`
}

// +kubebuilder:object:root=true
type InferenceServiceList struct {
	metav1.TypeMeta `json:",inline"`
	metav1.ListMeta `json:"metadata,omitempty"`
	Items           []InferenceService `json:"items"`
}

type InferenceServiceSpec struct {
	ModelRef string `json:"modelRef"`
	// +kubebuilder:default=RoundRobin
	// +kubebuilder:validation:Enum=RoundRobin;LeastOutstanding;QueueAware;PrefixAware
	Policy string `json:"policy,omitempty"`
	// +kubebuilder:default=16
	// +kubebuilder:validation:Minimum=0
	// +kubebuilder:validation:Maximum=512
	QueueLimit *int `json:"queueLimit,omitempty"`
	// +kubebuilder:default=1000
	// +kubebuilder:validation:Minimum=1
	QueueTimeoutMillis int `json:"queueTimeoutMillis,omitempty"`
	// +kubebuilder:default=30000
	// +kubebuilder:validation:Minimum=1
	RequestTimeoutMillis int          `json:"requestTimeoutMillis,omitempty"`
	Autoscaling          *Autoscaling `json:"autoscaling,omitempty"`
}

// +kubebuilder:validation:XValidation:rule="self.minReplicas <= self.maxReplicas",message="minReplicas must not exceed maxReplicas"
type Autoscaling struct {
	// +kubebuilder:validation:Minimum=1
	MinReplicas int32 `json:"minReplicas"`
	// +kubebuilder:validation:Minimum=1
	// +kubebuilder:validation:Maximum=32
	MaxReplicas int32 `json:"maxReplicas"`
	// +kubebuilder:validation:Minimum=1
	TTFTMillis int `json:"ttftMillis"`
	// +kubebuilder:validation:Minimum=1
	TargetQueue int `json:"targetQueue"`
	// +kubebuilder:default=90
	// +kubebuilder:validation:Minimum=10
	DownscaleSeconds int `json:"downscaleSeconds,omitempty"`
}

type InferenceServiceStatus struct {
	ObservedGeneration int64              `json:"observedGeneration,omitempty"`
	ReadyEndpoints     int32              `json:"readyEndpoints,omitempty"`
	Conditions         []metav1.Condition `json:"conditions,omitempty"`
}
