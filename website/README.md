# secondpressing.com

A static, single-page site: plain HTML and CSS, no JavaScript, no cookies.
The one third-party request is the MacPip badge image in the home page footer
(fonts are self-hosted). Everything the site serves is in `public/`.

| Path | What |
|---|---|
| `public/index.html` | The page |
| `public/404.html` | "Not found" page |
| `public/.htaccess` | Server settings: HTTPS + bare-domain redirect, caching, compression, security headers |
| `public/assets/site.css` | Styles (bump `?v=` in the HTML after editing, so browsers refetch) |
| `public/assets/fonts/` | IBM Plex subsets (WOFF2, SIL OFL 1.1) |
| `public/assets/header-icon.svg`, `favicon.svg`, `apple-touch-icon.png` | The logo's cartridge icon: header icon, favicon and home-screen icon, from `brand/export.py` |
| `public/assets/repair.svg` | Hero strip chart: real engine output; rebuild with `tools/make_figure.py` |
| `public/assets/og.png` | Share image; rebuild with `tools/render_images.sh` |

## Preview locally

```sh
cd website/public && python3 -m http.server 8000
```

Then open http://localhost:8000. `index.html` links its files relatively
(`assets/…`), so it also opens straight from Finder and in Pinegrow. Keep it
that way. `404.html` must keep site-absolute paths (`/assets/…`), because
it is served for missing pages at any depth.

## Visual editing

Pinegrow (`brew install --cask pinegrow`) edits these files in place:
*Open project* › `website/public`. Its own files (`_pgbackup/`, `_pginfo/`,
`pinegrow.json`) stay local: they are git-ignored and left out of the zip.
To bundle the site as a zip:

```sh
cd website/public && zip -qr -X ../secondpressing-site.zip . -x '*.DS_Store' -x '_pgbackup/*' -x '_pginfo/*' -x 'pinegrow.json'
```

## Hosting

The site moved from Bluehost to **Cloudflare** in December 2026. The Bluehost
account, its SSH key and the old `deploy.sh` upload script are no longer used.

- **DNS** is at Cloudflare (name servers `*.ns.cloudflare.com`).
- **Email** for `hello@secondpressing.com`, the address the page gives for the
  beta, goes to iCloud (`mx01`/`mx02.mail.icloud.com`).
- **Installers are not hosted on the site.** Cloudflare redirects
  `/downloads/<OS>/2ndPressing-<version><rest>` to the GitHub release asset
  of the same name, `releases/download/v<version>/2ndPressing-<version><rest>`.
  That redirect rule is set up in Cloudflare, not in this repo.
- The live headers (HTTPS redirect, CSP, `noindex` on `/beta` and `/downloads`)
  and the private preview's password gate currently behave as `.htaccess`
  and `index.php` describe.

After publishing a change, check:
- `http://secondpressing.com` and `https://www.secondpressing.com` both land
  on `https://secondpressing.com/`.
- `/nothing-here` shows the 404 page.
- Pasting the URL into Messages or Slack shows the share image.

## Beta download page

`public/beta/index.html` is **unlisted**:
- It isn't linked from the homepage and isn't in the sitemap.
- `/beta` and `/downloads` are served with `X-Robots-Tag: noindex`.

Email `https://secondpressing.com/beta/` to testers. Its download links
(`/downloads/macOS/…`, `/downloads/Windows/…`) redirect to the matching
GitHub release, so installers never need to be copied into `public/downloads/`
or uploaded to the site.

To publish a new build:
1. Run `runtime/release/macos/build-release.sh` (and the Windows release
   workflow).
2. Create the GitHub release `v<version>` and attach the installers under their
   usual names: `2ndPressing-<version>.pkg` and
   `2ndPressing-<version>-windows-x64-setup.exe`.
3. In `beta/index.html`, update the version, file names, sizes and SHA-256
   (`shasum -a 256 <file>`), then publish the site.

## Editing

Text lives in `public/index.html`. Measurement figures and footnotes come
from `marketing/performance-marketing.md` and the runtime's README. Keep them
in step when results change.

The Content-Security-Policy in `.htaccess` allows only files from the site
itself, with no scripts, inline styles or external fonts. If you later add
analytics, an embedded video or a form service, the policy has to be widened
for it.
