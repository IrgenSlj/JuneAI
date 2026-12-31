#!/bin/sh
# Puts June together as a Mac app: make.sh BUILT [TO]. BUILT is the folder with
# june, june-desk and the calendar's helper; June.app is made in the folder TO,
# or in BUILT. It is signed for this Mac alone.
set -eu
from=$(cd "$(dirname "$0")" && pwd)
built=${1:?the folder that holds june and june-desk}
to=${2:-$built}
app="$to/June.app"
new="$to/.June.app.new"
rm -rf "$new"
mkdir -p "$new/Contents/MacOS" "$new/Contents/Resources"
version=$("$built/june-desk" --version | awk '{print $2}')
sed "s/VERSION/$version/" "$from/Info.plist" > "$new/Contents/Info.plist"

cp -p "$built/june" "$built/june-desk" "$new/Contents/MacOS/"
helper="June Calendar.app"
# As it is: signed again, it would have to be allowed again.
[ ! -d "$built/$helper" ] || cp -Rp "$built/$helper" "$new/Contents/MacOS/"

sizes="$new/June.iconset"
mkdir "$sizes"
for size in 16 32 128 256 512; do
	sips -z "$size" "$size" "$from/icon.png" --out "$sizes/icon_${size}x$size.png" > /dev/null
	double=$((size * 2))
	sips -z "$double" "$double" "$from/icon.png" --out "$sizes/icon_${size}x$size@2x.png" > /dev/null
done
iconutil -c icns "$sizes" -o "$new/Contents/Resources/June.icns"
rm -rf "$sizes"

# Signing sets a new time; by the time it was built June knows an older one.
codesign --force --sign - "$new/Contents/MacOS/june" 2>/dev/null
touch -r "$built/june" "$new/Contents/MacOS/june"
codesign --force --sign - "$new" 2>/dev/null
codesign --verify --deep --strict "$new"
# A June that is open keeps the files it started from.
[ ! -d "$app" ] || mv "$app" "$to/.June.app.old"
mv "$new" "$app"
rm -rf "$to/.June.app.old"
