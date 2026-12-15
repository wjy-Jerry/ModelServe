package controller

import (
	"time"

	api "github.com/wjy-Jerry/ModelServe/kube/api/v1alpha1"
	"github.com/wjy-Jerry/ModelServe/kube/internal/routing"
)

type scaleState struct {
	quietSince  time.Time
	consecutive int
}

func (s *scaleState) decide(now time.Time, spec api.Autoscaling, current, ready int32, snap routing.Snapshot) int32 {
	if current < spec.MinReplicas {
		return spec.MinReplicas
	}
	if current > spec.MaxReplicas {
		return spec.MaxReplicas
	}
	// Do not compound a step while pods from a recent rollout or scale are starting.
	if ready < current {
		s.quietSince = time.Time{}
		s.consecutive = 0
		return current
	}
	pressure := snap.Waiting >= spec.TargetQueue || (snap.Active > 0 && snap.Samples >= 5 &&
		snap.P95 > time.Duration(spec.TTFTMillis)*time.Millisecond)
	if pressure {
		s.quietSince = time.Time{}
		s.consecutive++
		if current < spec.MaxReplicas && s.consecutive >= 2 {
			s.consecutive = 0
			return current + 1
		}
		return current
	}
	s.consecutive = 0
	if snap.Active > 0 || snap.Waiting > 0 {
		s.quietSince = time.Time{}
		return current
	}
	if s.quietSince.IsZero() {
		s.quietSince = now
	}
	window := spec.DownscaleSeconds
	if window == 0 {
		window = 90
	}
	if current > spec.MinReplicas && now.Sub(s.quietSince) >= time.Duration(window)*time.Second {
		s.quietSince = now
		return current - 1
	}
	return current
}
