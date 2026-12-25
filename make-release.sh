#!/bin/sh
# Builds a universal (Apple silicon and Intel) release app and a DMG in dist/.
#
# By default the app is signed for local use only, so other Macs will block it.
# For a public release, sign with a Developer ID certificate and have Apple notarise it:
#
#   xcrun notarytool store-credentials oas     (once; saves your Apple sign-in in the keychain)
#   SIGN_IDENTITY="Developer ID Application" NOTARY_PROFILE=oas ./make-release.sh
set -eu
cd "$(dirname "$0")"
IDENTITY=${SIGN_IDENTITY:--}
WORK=$(mktemp -d)
trap 'rm -rf "$WORK"' EXIT

# Signing without the debugging entitlement that ordinary builds add.
xcodebuild -quiet -project App/OpenAnalysisStudio.xcodeproj -scheme OpenAnalysisStudio \
  -configuration Release -destination 'generic/platform=macOS' -derivedDataPath "$WORK/build" \
  ARCHS="arm64 x86_64" ONLY_ACTIVE_ARCH=NO CODE_SIGN_INJECT_BASE_ENTITLEMENTS=NO \
  CODE_SIGN_STYLE=Manual CODE_SIGN_IDENTITY=- build

APP="$WORK/build/Build/Products/Release/Open Analysis Studio.app"
# Sign here rather than in Xcode, so the project needs no developer team.
[ "$IDENTITY" = - ] || codesign --force --options runtime --timestamp \
  --entitlements App/OpenAnalysisStudio.entitlements --sign "$IDENTITY" "$APP"
codesign -d --entitlements - --xml "$APP" 2>/dev/null | grep -q com.apple.security.app-sandbox || {
  echo "error: the release app is not sandboxed" >&2
  exit 1
}
VERSION=$(defaults read "$APP/Contents/Info" CFBundleShortVersionString)
mkdir -p dist "$WORK/dmg"
rm -rf "dist/Open Analysis Studio.app"
ditto "$APP" "dist/Open Analysis Studio.app"
ditto "$APP" "$WORK/dmg/Open Analysis Studio.app"
ln -s /Applications "$WORK/dmg/Applications"
hdiutil create -quiet -ov -volname "Open Analysis Studio" -srcfolder "$WORK/dmg" -format UDZO \
  "dist/OpenAnalysisStudio-$VERSION.dmg"
DMG="dist/OpenAnalysisStudio-$VERSION.dmg"
[ "$IDENTITY" = - ] || codesign --sign "$IDENTITY" --timestamp "$DMG"
if [ -n "${NOTARY_PROFILE:-}" ]; then
  xcrun notarytool submit "$DMG" --keychain-profile "$NOTARY_PROFILE" --wait
  xcrun stapler staple "$DMG"  # fails, and so stops here, if Apple rejected the app
  spctl --assess --type open --context context:primary-signature -v "$DMG"
fi
echo "$DMG"
