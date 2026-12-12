Test-only TLS fixtures: a throwaway CA, a `localhost` leaf signed by it, and the leaf's key.
They protect nothing and are valid for 100 years. Never trust `ca.der` outside tests.
Regenerate with `sh make.sh` (OpenSSL 1.1.1 or newer).
