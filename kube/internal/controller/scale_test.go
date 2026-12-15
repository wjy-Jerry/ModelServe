package controller

import (
	"testing"
	"time"

	api "github.com/wjy-Jerry/ModelServe/kube/api/v1alpha1"
	"github.com/wjy-Jerry/ModelServe/kube/internal/routing"
)

func TestScaleRequiresSustainedPressureAndColdStartReadiness(t *testing.T) {
	now := time.Now()
	s := scaleState{}
	cfg := api.Autoscaling{MinReplicas: 1, MaxReplicas: 4, TargetQueue: 2, TTFTMillis: 200, DownscaleSeconds: 20}
	load := routing.Snapshot{Active: 2, Waiting: 4}
	if got := s.decide(now, cfg, 1, 1, load); got != 1 {
		t.Fatal(got)
	}
	if got := s.decide(now.Add(time.Second), cfg, 1, 1, load); got != 2 {
		t.Fatal(got)
	}
	for i := 2; i < 6; i++ {
		if got := s.decide(now.Add(time.Duration(i)*time.Second), cfg, 2, 1, load); got != 2 {
			t.Fatalf("scaled through cold start %d", got)
		}
	}
	idle := routing.Snapshot{}
	if got := s.decide(now.Add(10*time.Second), cfg, 2, 2, idle); got != 2 {
		t.Fatal(got)
	}
	if got := s.decide(now.Add(29*time.Second), cfg, 2, 2, idle); got != 2 {
		t.Fatal(got)
	}
	if got := s.decide(now.Add(31*time.Second), cfg, 2, 2, idle); got != 1 {
		t.Fatal(got)
	}
}

func TestScaleUsesTTFTOnlyFromRecentSuccessfulSamples(t *testing.T) {
	now := time.Now()
	s := scaleState{}
	cfg := api.Autoscaling{MinReplicas: 1, MaxReplicas: 2, TargetQueue: 2, TTFTMillis: 200}
	load := routing.Snapshot{Active: 1, Samples: 4, P95: 300 * time.Millisecond}
	for i := 0; i < 3; i++ {
		if got := s.decide(now, cfg, 1, 1, load); got != 1 {
			t.Fatal(got)
		}
	}
	load.Samples = 6
	if got := s.decide(now, cfg, 1, 1, load); got != 1 {
		t.Fatal(got)
	}
	if got := s.decide(now, cfg, 1, 1, load); got != 2 {
		t.Fatal(got)
	}
}
