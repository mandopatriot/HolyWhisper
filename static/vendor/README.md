# Bundled third-party assets

The dashboard and analytics pages load these from the image, so the browser makes no outside requests for them. Each keeps its own licence, which is not HolyWhisper's AGPL-3.0.

| Asset | Version | Source | Licence | Licence file |
| --- | --- | --- | --- | --- |
| ApexCharts (`apexcharts/apexcharts.min.js`) | 4.7.0 | npm `apexcharts@4.7.0`, `dist/apexcharts.min.js` | MIT | `apexcharts/LICENSE` |
| Outfit | Google Fonts, 2026-12-21 | fonts.googleapis.com | SIL Open Font License 1.1 | `fonts/OFL-outfit.txt` |
| Roboto Flex | Google Fonts, 2026-12-21 | fonts.googleapis.com | SIL Open Font License 1.1 | `fonts/OFL-robotoflex.txt` |
| Roboto | Google Fonts, 2026-12-21 | fonts.googleapis.com | SIL Open Font License 1.1 | `fonts/OFL-roboto.txt` |
| Roboto Mono | Google Fonts, 2026-12-21 | fonts.googleapis.com | SIL Open Font License 1.1 | `fonts/OFL-robotomono.txt` |
| Material Symbols Rounded | Google Fonts, 2026-12-21 | fonts.googleapis.com | Apache License 2.0 | `fonts/LICENSE-material-icons.txt` |
| Material Icons Sharp | Google Fonts, 2026-12-21 | fonts.googleapis.com | Apache License 2.0 | `fonts/LICENSE-material-icons.txt` |

ApexCharts stays on 4.7.0 because it is the last release under the MIT licence. From 5.0 on, ApexCharts ships under its own dual licence.

`fonts/fonts.css` is the three Google Fonts stylesheets the pages used to link, with each font file's URL pointed at its local copy. The font files are the WOFF2 files those stylesheets named, unchanged.

The Swagger UI files that `/docs` uses are not in this folder. The Dockerfile copies them from the pinned `swaggerapi/swagger-ui` image (Apache License 2.0).
