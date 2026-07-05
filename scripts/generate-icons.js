// Regenerate app icons (favicon + PWA/Apple touch icons) from src/logo.svg.
//
// One-off dev utility — not part of the build. Requires `sharp` and
// `png-to-ico` (not app dependencies), and must be run from the repo root:
//
//   npm i -D sharp png-to-ico
//   node scripts/generate-icons.js
//
const sharp = require('sharp');
const _pngToIco = require('png-to-ico');
const pngToIco = _pngToIco.default || _pngToIco; // handle CJS/ESM default export
const fs = require('fs');
const svg = fs.readFileSync('src/logo.svg');
const sizes = { 'public/logo192.png':192, 'public/logo512.png':512, 'public/apple-touch-icon.png':180, '_fav64.png':64, '_fav32.png':32, '_fav16.png':16 };
(async () => {
  for (const [out,size] of Object.entries(sizes)) {
    await sharp(svg,{density:512}).resize(size,size).png().toFile(out);
    console.log('wrote', out, size);
  }
  const buf = await pngToIco(['_fav16.png','_fav32.png','_fav64.png']);
  fs.writeFileSync('public/favicon.ico', buf);
  console.log('wrote public/favicon.ico');
  ['_fav16.png','_fav32.png','_fav64.png'].forEach(f=>fs.unlinkSync(f));
})();
