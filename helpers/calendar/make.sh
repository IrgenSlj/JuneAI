#!/bin/sh
# Builds June's calendar helper into the folder DIR, beside the program june:
# make.sh DIR. It needs the Swift compiler of Apple's command line tools.
set -eu
from=$(cd "$(dirname "$0")" && pwd)
app="${1:?the folder that holds june}/June Calendar.app"
new="$app.new"
rm -rf "$new"
mkdir -p "$new/Contents/MacOS"
cp "$from/Info.plist" "$new/Contents/"
swiftc -O "$from/calendar.swift" -o "$new/Contents/MacOS/calendar"
codesign --force --sign - "$new" 2>/dev/null
codesign --verify --strict "$new"
rm -rf "$app"
mv "$new" "$app"
