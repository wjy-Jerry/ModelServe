package routing

import (
	"context"
	"errors"
	"sort"
	"sync"
	"time"
)

var ErrEmpty = errors.New("no ready inference workers")
var ErrQueue = errors.New("inference queue full")

type Endpoint struct {
	ID, URL, Model string
	Capacity       int
}

type Config struct {
	Policy                       string
	QueueLimit                   int
	QueueTimeout, RequestTimeout time.Duration
}

type Target struct {
	Endpoint
	Active, Work int
	Warm         map[string]time.Time
}

type Pool struct {
	mu              sync.Mutex
	config          Config
	targets         map[string]*Target
	waiting, cursor int
	change          chan struct{}
	samples         []sample
}

type sample struct {
	at   time.Time
	ttft time.Duration
	good bool
}

type Snapshot struct {
	Ready, Active, Waiting, Samples int
	P95                             time.Duration
}

func NewPool() *Pool {
	return &Pool{targets: map[string]*Target{}, change: make(chan struct{})}
}

func (p *Pool) signal() {
	close(p.change)
	p.change = make(chan struct{})
}

func (p *Pool) Update(config Config, items []Endpoint) {
	p.mu.Lock()
	defer p.mu.Unlock()
	old := p.targets
	p.targets = make(map[string]*Target, len(items))
	for _, endpoint := range items {
		if t, ok := old[endpoint.ID]; ok && t.URL == endpoint.URL && t.Model == endpoint.Model {
			t.Endpoint = endpoint
			p.targets[endpoint.ID] = t
		} else {
			p.targets[endpoint.ID] = &Target{Endpoint: endpoint, Warm: make(map[string]time.Time)}
		}
	}
	p.config = config
	p.signal()
}

func prune(samples []sample, now time.Time) []sample {
	i := 0
	for i < len(samples) && now.Sub(samples[i].at) > 30*time.Second {
		i++
	}
	return samples[i:]
}

func (p *Pool) Snapshot() Snapshot {
	p.mu.Lock()
	defer p.mu.Unlock()
	s := Snapshot{Ready: len(p.targets), Waiting: p.waiting}
	for _, t := range p.targets {
		s.Active += t.Active
	}
	p.samples = prune(p.samples, time.Now())
	ttfts := make([]time.Duration, 0, len(p.samples))
	for _, item := range p.samples {
		if item.good && item.ttft > 0 {
			ttfts = append(ttfts, item.ttft)
		}
	}
	s.Samples = len(ttfts)
	if s.Samples > 0 {
		sort.Slice(ttfts, func(i, j int) bool { return ttfts[i] < ttfts[j] })
		s.P95 = ttfts[(95*len(ttfts)+99)/100-1]
	}
	return s
}

func (p *Pool) Config() Config {
	p.mu.Lock()
	defer p.mu.Unlock()
	return p.config
}

type Lease struct {
	Endpoint
	Affinity bool
	Finish   func(ttft time.Duration, succeeded bool)
}

func (p *Pool) pick(prefix []string, now time.Time) (*Target, bool) {
	candidates := make([]*Target, 0, len(p.targets))
	for _, t := range p.targets {
		if t.Active < t.Capacity {
			candidates = append(candidates, t)
		}
	}
	if len(candidates) == 0 {
		return nil, false
	}
	sort.Slice(candidates, func(i, j int) bool { return candidates[i].ID < candidates[j].ID })
	first := p.cursor % len(candidates)
	winner := candidates[first]
	p.cursor = (p.cursor + 1) % len(candidates)
	var bestAffinity bool
	if p.config.Policy == "RoundRobin" || p.config.Policy == "" {
		return winner, false
	}
	score := func(t *Target) (float64, bool) {
		if p.config.Policy == "LeastOutstanding" {
			return float64(t.Active), false
		}
		cost := float64(t.Work) / float64(t.Capacity)
		if p.config.Policy == "PrefixAware" {
			for i := len(prefix) - 1; i >= 0; i-- {
				if until := t.Warm[prefix[i]]; now.Before(until) {
					// Compensate for likely prefix reuse while still charging queued work.
					return cost - float64(i+1)*24, true
				}
			}
		}
		return cost, false
	}
	best, bestAffinity := score(winner)
	for i := 1; i < len(candidates); i++ {
		t := candidates[(first+i)%len(candidates)]
		value, hit := score(t)
		if value < best {
			winner, best, bestAffinity = t, value, hit
		}
	}
	return winner, bestAffinity
}

func (p *Pool) Acquire(ctx context.Context, work int, prefix []string) (*Lease, error) {
	p.mu.Lock()
	if len(p.targets) == 0 {
		p.mu.Unlock()
		return nil, ErrEmpty
	}
	ctx, cancel := context.WithTimeout(ctx, p.config.QueueTimeout)
	defer cancel()
	queued := false
	defer func() {
		if queued {
			p.waiting--
		}
		p.mu.Unlock()
	}()
	for {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		t, hit := p.pick(prefix, time.Now())
		if t != nil {
			t.Active++
			t.Work += work
			var once sync.Once
			return &Lease{Endpoint: t.Endpoint, Affinity: hit, Finish: func(ttft time.Duration, good bool) {
				once.Do(func() {
					p.mu.Lock()
					defer p.mu.Unlock()
					t.Active--
					t.Work -= work
					now := time.Now()
					p.samples = append(prune(p.samples, now), sample{now, ttft, good})
					if len(p.samples) > 256 {
						p.samples = p.samples[len(p.samples)-256:]
					}
					if good {
						for _, key := range prefix {
							if len(t.Warm) >= 128 {
								var oldest string
								for k, until := range t.Warm {
									if oldest == "" || until.Before(t.Warm[oldest]) {
										oldest = k
									}
								}
								delete(t.Warm, oldest)
							}
							t.Warm[key] = now.Add(2 * time.Minute)
						}
					}
					p.signal()
				})
			}}, nil
		}
		if len(p.targets) == 0 {
			return nil, ErrEmpty
		}
		if !queued {
			if p.waiting >= p.config.QueueLimit {
				return nil, ErrQueue
			}
			p.waiting++
			queued = true
		}
		change := p.change
		p.mu.Unlock()
		select {
		case <-ctx.Done():
		case <-change:
		}
		p.mu.Lock()
	}
}

type Registry struct {
	mu     sync.RWMutex
	routes map[string]*Pool
}

func NewRegistry() *Registry { return &Registry{routes: map[string]*Pool{}} }
func (r *Registry) Put(name string, config Config, items []Endpoint) *Pool {
	r.mu.Lock()
	defer r.mu.Unlock()
	pool := r.routes[name]
	if pool == nil {
		pool = NewPool()
		r.routes[name] = pool
	}
	pool.Update(config, items)
	return pool
}
func (r *Registry) Get(name string) *Pool {
	r.mu.RLock()
	defer r.mu.RUnlock()
	return r.routes[name]
}
func (r *Registry) Remove(name string) {
	r.mu.Lock()
	defer r.mu.Unlock()
	if pool := r.routes[name]; pool != nil {
		pool.Update(pool.Config(), nil)
	}
	delete(r.routes, name)
}
func (r *Registry) Names() []string {
	r.mu.RLock()
	defer r.mu.RUnlock()
	names := make([]string, 0, len(r.routes))
	for name := range r.routes {
		names = append(names, name)
	}
	sort.Strings(names)
	return names
}
