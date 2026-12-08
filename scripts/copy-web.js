// Copies the website files into www/, which Capacitor packs into the Android app.
const fs = require("fs");
const path = require("path");

const root = path.join(__dirname, "..");
const out = path.join(root, "www");
const items = ["index.html", "manifest.webmanifest", "sw.js", "css", "js", "icons"];

fs.rmSync(out, { recursive: true, force: true });
fs.mkdirSync(out);
for (const item of items) {
  fs.cpSync(path.join(root, item), path.join(out, item), { recursive: true });
}
console.log("Web files copied to www/");
