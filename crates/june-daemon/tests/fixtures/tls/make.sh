#!/bin/sh
# Regenerates the test-only TLS fixtures. Needs OpenSSL 1.1.1 or newer.
# Run from this folder: sh make.sh
set -eu
days=36500
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT

openssl req -x509 -newkey rsa:2048 -nodes -keyout "$work/ca.key" -out "$work/ca.pem" \
  -days "$days" -subj "/CN=June test CA" \
  -addext "basicConstraints=critical,CA:TRUE" -addext "keyUsage=critical,keyCertSign,cRLSign"

openssl req -newkey rsa:2048 -nodes -keyout "$work/leaf.key" -out "$work/leaf.csr" \
  -subj "/CN=localhost"

printf 'subjectAltName=DNS:localhost\nbasicConstraints=critical,CA:FALSE\nkeyUsage=critical,digitalSignature,keyEncipherment\nextendedKeyUsage=serverAuth\n' > "$work/leaf.ext"

openssl x509 -req -in "$work/leaf.csr" -CA "$work/ca.pem" -CAkey "$work/ca.key" \
  -CAcreateserial -out "$work/leaf.pem" -days "$days" -extfile "$work/leaf.ext"

openssl x509 -in "$work/ca.pem" -outform DER -out ca.der
openssl x509 -in "$work/leaf.pem" -outform DER -out localhost.der
openssl pkcs8 -topk8 -nocrypt -in "$work/leaf.key" -outform DER -out localhost.key.der
