#!/bin/bash
set -euo pipefail
if [[ -x "$HOME/jdk17/bin/javac" ]]; then export JAVA_HOME="$HOME/jdk17"; export PATH="$JAVA_HOME/bin:$PATH"; fi
cd "$(dirname "$0")"
sdk=${ANDROID_SDK_ROOT:-$HOME/android-sdk}
tools=$sdk/build-tools/34.0.0
platform=$sdk/platforms/android-34
mkdir -p build
cd build
for mod in api aidl shared provider; do
  f="$mod-13.1.5"
  test -s "$mod.aar" || curl -fsSL "https://repo.maven.apache.org/maven2/dev/rikka/shizuku/$mod/13.1.5/$f.aar" -o "$mod.aar"
done
sha256sum -c ../deps.sha256
for mod in api aidl shared provider; do unzip -p "$mod.aar" classes.jar > "$mod.jar"; done
tmp=$(mktemp -d)
trap 'find "$tmp" -depth -delete' EXIT
mkdir "$tmp/classes"
"$tools/aidl" -I../src -p"$platform/framework.aidl" -o"$tmp" ../src/io/phonepilot/vision/IScreen.aidl
javac -encoding UTF-8 --release 8 -cp "$platform/android.jar:api.jar:shared.jar:aidl.jar:provider.jar" -d "$tmp/classes" ../src/io/phonepilot/vision/*.java "$tmp/io/phonepilot/vision/IScreen.java"
jar cf "$tmp/main.jar" -C "$tmp/classes" .
"$tools/d8" --min-api 26 --lib "$platform/android.jar" --output "$tmp" "$tmp/main.jar" api.jar shared.jar aidl.jar provider.jar
"$tools/aapt" package -f -M ../AndroidManifest.xml -S ../res -A ../assets -I "$platform/android.jar" -F "$tmp/app.apk"
(cd "$tmp" && zip -q app.apk classes.dex)
"$tools/zipalign" -f 4 "$tmp/app.apk" "$tmp/aligned.apk"
ks=$HOME/.android/debug.keystore
if ! test -f "$ks"; then
  mkdir -p "$HOME/.android"
  keytool -genkeypair -keystore "$ks" -storepass android -keypass android -alias androiddebugkey -dname "CN=Android Debug" -keyalg RSA -validity 10000
fi
"$tools/apksigner" sign --ks "$ks" --ks-pass pass:android --key-pass pass:android --out PhonePilot.apk "$tmp/aligned.apk"
"$tools/apksigner" verify PhonePilot.apk
