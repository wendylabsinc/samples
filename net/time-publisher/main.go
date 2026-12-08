// time-publisher: answers "what is the current time?" over HTTP and
// publishes a custom _wendytime._tcp mDNS service for it, using the
// hashicorp/mdns library (raw multicast under the hood; co-binds :5353
// with the agent bridge via SO_REUSEADDR on Linux).
//
// On a Wendy device with this port published on Wendy Net, the
// agent observes this multicast on the app container network and signs the
// record into the Wendy Net service catalog, exporting it to every Wendy Net peer.
package main

import (
	"encoding/json"
	"fmt"
	"net"
	"net/http"
	"os"
	"os/signal"
	"strings"
	"syscall"
	"time"

	"github.com/hashicorp/mdns"
)

const (
	port        = 8080
	serviceType = "_wendytime._tcp"
)

func hostname() string {
	if h := os.Getenv("TIME_SERVICE_HOSTNAME"); h != "" {
		return strings.TrimSuffix(h, ".local")
	}
	if h := os.Getenv("WENDY_DEVICE_HOSTNAME"); h != "" {
		return strings.TrimSuffix(h, ".local")
	}
	if h, err := os.Hostname(); err == nil {
		if i := strings.IndexByte(h, '.'); i >= 0 {
			return h[:i]
		}
		return h
	}
	return "unknown"
}

// Wendy runs this sample on an isolated container network. Publish the
// address and join the multicast group on the same interface.
func multicastAddress() (*net.Interface, net.IP, error) {
	interfaces, err := net.Interfaces()
	if err != nil {
		return nil, nil, err
	}
	for _, iface := range interfaces {
		if iface.Flags&(net.FlagUp|net.FlagMulticast) != net.FlagUp|net.FlagMulticast || iface.Flags&net.FlagLoopback != 0 {
			continue
		}
		addresses, err := iface.Addrs()
		if err != nil {
			return nil, nil, err
		}
		for _, addr := range addresses {
			if network, ok := addr.(*net.IPNet); ok && network.IP.To4() != nil {
				return &iface, network.IP.To4(), nil
			}
		}
	}
	return nil, nil, fmt.Errorf("container has no multicast IPv4 interface")
}

func run() error {
	iface, ip, err := multicastAddress()
	if err != nil {
		return err
	}
	host := hostname()
	fmt.Printf("time-publisher: host=%s ip=%s port=%d\n", host, ip, port)
	listener, err := net.Listen("tcp4", fmt.Sprintf(":%d", port))
	if err != nil {
		return fmt.Errorf("HTTP listener: %w", err)
	}
	defer listener.Close()

	instance := "WendyTime-" + host
	svc, err := mdns.NewMDNSService(instance, serviceType, "", "", port,
		[]net.IP{ip}, []string{"path=/", "format=json"})
	if err != nil {
		return fmt.Errorf("mdns service: %w", err)
	}
	server, err := mdns.NewServer(&mdns.Config{Zone: svc, Iface: iface})
	if err != nil {
		return fmt.Errorf("mdns server: %w", err)
	}
	defer server.Shutdown()
	fmt.Printf("time-publisher: published %s.%s.local -> %s:%d\n", instance, serviceType, ip, port)

	mux := http.NewServeMux()
	mux.HandleFunc("GET /{$}", func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		if err := json.NewEncoder(w).Encode(struct {
			Time time.Time `json:"time"`
			Host string    `json:"host"`
		}{time.Now().UTC(), host}); err != nil {
			fmt.Fprintf(os.Stderr, "time-publisher: writing response: %v\n", err)
		}
	})
	srv := &http.Server{Addr: fmt.Sprintf(":%d", port), Handler: mux, ReadHeaderTimeout: 5 * time.Second}
	fmt.Printf("time-publisher: serving http://0.0.0.0:%d/\n", port)

	stop := make(chan os.Signal, 1)
	signal.Notify(stop, syscall.SIGTERM, syscall.SIGINT)
	defer signal.Stop(stop)
	done := make(chan struct{})
	defer close(done)
	go func() {
		select {
		case <-stop:
			srv.Close()
		case <-done:
		}
	}()
	if err := srv.Serve(listener); err != http.ErrServerClosed {
		return fmt.Errorf("HTTP server: %w", err)
	}
	fmt.Println("time-publisher: exiting (records expire by TTL)")
	return nil
}

func main() {
	if err := run(); err != nil {
		fmt.Fprintln(os.Stderr, "time-publisher:", err)
		os.Exit(1)
	}
}
