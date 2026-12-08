// Adds camera permission to the generated Android project so the webcam works in the app.
const fs = require("fs");
const path = require("path");

const file = path.join(__dirname, "..", "android", "app", "src", "main", "AndroidManifest.xml");
let xml = fs.readFileSync(file, "utf8");
const lines = [
  '<uses-permission android:name="android.permission.CAMERA" />',
  '<uses-feature android:name="android.hardware.camera" android:required="false" />',
];
for (const line of lines) {
  if (!xml.includes(line)) xml = xml.replace("</manifest>", `    ${line}\n</manifest>`);
}
fs.writeFileSync(file, xml);
console.log("AndroidManifest.xml: camera permission added");
