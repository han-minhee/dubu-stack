#!/bin/sh
set -eu
for delay in 0 5 20; do
    sleep "$delay"
    if apt-get -o Acquire::Retries=2 -o Acquire::http::No-Cache=true -o APT::Update::Error-Mode=any update; then
        exit 0
    fi
done
exit 1
