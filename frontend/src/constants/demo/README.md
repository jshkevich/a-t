# Synthetic demo data

This directory contains the deterministic demo workspace used by `/import`:

- `export.json` — a synthetic Telegram Desktop `result.json` with five chats,
  account metadata, subscriptions, forwards, a service message, media-only
  messages, and local attachments (9 realistic CC0 demo photos, DOCX and TXT).
- `profile.json` — a source-linked synthetic profile for instant presentation.
  It covers demographics, birthday-based age, occupation, three locations,
  timezone, activity, sentiment, style, patterns, keywords, five interests,
  profile history, identifiers (3 phones, 3 emails, 2 addresses, 2 messengers),
  link resources, all seven risk-discovery categories, and the additional
  participation cascade.
- `demoMediaData.js` — base64 JPEG data for the nine realistic CC0 demo photos
  (`demo_sunset.jpg`, `demo_forest.jpg`, `demo_sea.jpg`, `demo_city.jpg`,
  `demo_cat.jpg`, `demo_flowers.jpg`, `demo_coffee.jpg`, `demo_car_red.jpg`,
  `demo_car_blue.jpg`). Credits and licenses are listed in `PHOTO_CREDITS.md`.
- `profile.test.js` — verifies that every saved message source and discovery hit
  resolves to the exact raw export message.

The data is fictional. Names, phone numbers, addresses, links, and risk examples
are for interface demonstration only and must not be interpreted as a real
person or a real Telegram export.

Regenerate both JSON files after changing the generator:

```bash
python backend/tools/build_demo_profile.py
```

The UI offers two paths:

1. **Открыть синтетический демо-профиль** — prepares the final DOCX through the
   regular export endpoint and previews that exact file with `docx-preview`.
   The saved Blob is reused for DOCX download; PDF is generated on request.
2. **Загрузить демо-экспорт** — creates `result.json` plus local attachment
   files and opens the regular search workspace. Select Alexander and run the
   participant profile to exercise the real analysis-job, report, and history
   workflow. Model-dependent results may differ from the prepared profile.
