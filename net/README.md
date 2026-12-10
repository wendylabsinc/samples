# Wendy Net service discovery and Wi-Fi Aware camera

## Set up two devices

Use two enrolled Linux devices in the same Wendy Cloud organisation, a signed-in Wendy CLI and a running Docker builder. The first three apps require an agent that supports virtual networking and DNS-SD rules under `network`. Their manifests enable discovery over Wendy Net only. The camera example at the end pairs a Pi directly with an Android phone and can be run separately.

Run these commands from the repository's `net` directory. Use `wendy discover --timeout 5s` to find the two device addresses. Set `A` to the server and `B` to the browser. The HTTP services accept Wendy Net connections while their DNS-SD advertisements are live. Verify readiness by fetching through the browser sample on B.

```sh
A=server.local
B=browser.local
for DEVICE in "$A" "$B"; do
  wendy --device "$DEVICE" device info
  wendy --device "$DEVICE" net status
done
```

The devices need an authenticated route to each other. If they are already connected, proceed to the samples. To enable Wendy Net over an ordinary Ethernet or Wi-Fi LAN, run the following on the devices that need it. Choose the carriers available on your devices. Omitted settings keep their saved values.

```sh
wendy --device "$A" net configure --participate=true --ethernet=true --infrastructure-wifi=true
wendy --device "$B" net configure --participate=true --ethernet=true --infrastructure-wifi=true
wendy --device "$B" net topology
```

## Optional internet roaming

For a separate roaming test, first note the saved settings from `net status`. Keep A online. B needs a working Wendy Net link to A over a carrier it will retain when you disconnect its independent uplink. Run `wendy cloud discover --json` and set `B_CLOUD` to the `selector` for B. Verify that the last command below can reach B before disconnecting its uplink.

```sh
wendy --device "$A" net configure --share-uplink=true
wendy --device "$B" net configure --roam=true
wendy --device "$B_CLOUD" net status
```

Once B's independent uplink is disconnected, repeat the last command through Cloud. Look for a roaming runtime state and the gateway principal. Reconnect the uplink and restore any settings you changed.

## time-publisher: JSON over HTTP

Publishes `_wendytime._tcp` using raw mDNS, without Avahi. Serves the current
UTC time and hostname as JSON on port 8080.

```bash
wendy --device "$A" run --prefix time-publisher --dockerfile Dockerfile --builder docker --detach --yes --skip-cloud-registration
wendy --device "$A" device logs --app com.example.go-time-publisher --tail 20 --no-follow
```

Expect `published ...` and `serving http://0.0.0.0:8080/`.

## time-browser: discovery and polling

Discovers publishers and polls them every 10 seconds. Logs show `discovered`,
then `addr=10.99.x.x:8080 status=200 answer={...}` for a Wendy Net peer.
Stopping a publisher produces `FAILED` polls, then `lost` after record expiry.

```bash
wendy --device "$B" run --prefix time-browser --dockerfile Dockerfile --builder docker --detach --yes --skip-cloud-registration
wendy --device "$B" device logs --app com.example.go-time-browser --tail 40 --no-follow
```

## time-web: HTML through Avahi

Serves an automatically refreshing time page on port 8081. Publishes
`_http._tcp` through the Avahi/DNS-SD API; the agent supplies its private
Avahi daemon and D-Bus via the app's `avahi` entitlement.

```bash
wendy --device "$A" run --prefix time-web --dockerfile Dockerfile --builder docker --detach --yes --skip-cloud-registration
wendy --device "$A" device logs --app com.example.go-time-web --tail 20 --no-follow
# Switch the browser to the web sample.
wendy --device "$B" run --prefix time-browser --dockerfile Dockerfile --builder docker --detach --yes --skip-cloud-registration --env TIME_BROWSER_SERVICE_TYPE=_http._tcp
wendy --device "$B" device logs --app com.example.go-time-browser --tail 40 --no-follow
```

Expect `avahi-compat service registered` on A, then discovery and
`addr=10.99.x.x:8081 status=200` with HTML on B.

## Clean up the time services

Stop the web service to see the browser report failed polls and then the loss of its discovery record. Remove the sample apps to finish.

```sh
wendy --device "$A" device apps stop com.example.go-time-web
wendy --device "$A" device apps remove com.example.go-time-web
wendy --device "$A" device apps remove com.example.go-time-publisher
wendy --device "$B" device apps remove com.example.go-time-browser
```

## NAN camera pair: customer controller connectivity

[nan-camera/rpi-nan-app](nan-camera/rpi-nan-app) captures and stores photos;
[nan-camera/android-nan-app](nan-camera/android-nan-app) previews, captures and
downloads them on Android. This demonstrates a customer's controller connecting
directly to a device over Wi-Fi Aware (NAN). The Pi uses Wendy's `nan`
entitlement. The apps handle discovery and data transfer directly. The current demo uses an open,
unencrypted NAN data path.

Requires a Pi with a supported NAN adapter and camera, and an Android 13+
phone supporting Wi-Fi Aware.

```bash
PI=camera-pi.local  # Replace with your Pi’s address.
wendy --device "$PI" run --prefix nan-camera/rpi-nan-app --dockerfile Dockerfile --builder docker --detach --yes --skip-cloud-registration
wendy --device "$PI" device logs --app sh.wendy.nan.rpi-camera --tail 20 --no-follow
(cd nan-camera/android-nan-app && ./gradlew assembleDebug)
adb install -r nan-camera/android-nan-app/app/build/outputs/apk/debug/app-debug.apk
```

See the Android [README](nan-camera/android-nan-app/README.md) for SDK/JDK setup.
Open **Wendy NAN Camera**, grant Nearby devices permission, scan and connect.
Expect a live preview. Use **Take photo** and **View** to download the original.
Preview requests pause during downloads; the footer shows the transfer speed.

When finished, stop the camera with `wendy --device "$PI" device apps stop sh.wendy.nan.rpi-camera`. Its originals are stored in the persistent photo volume.
