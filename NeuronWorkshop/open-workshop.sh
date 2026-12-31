#!/bin/sh
set -eu
base=$(CDPATH= cd -P -- "$(dirname -- "$0")" && pwd)
exec sh "$base/workshop.sh" studio "$@"
