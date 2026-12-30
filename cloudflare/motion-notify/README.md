# Motion notify Worker

Forwards motion alert JPEG thumbnails from the Orange Pi to [ntfy](https://ntfy.sh).

## Deploy

```bash
cd cloudflare/motion-notify
npx wrangler deploy
npx wrangler secret put PI_WEBHOOK_SECRET
npx wrangler secret put NTFY_TOPIC
# optional:
npx wrangler secret put NTFY_BASE    # default https://ntfy.sh
npx wrangler secret put NTFY_TOKEN
```

Webhook URL for the Pi (in `/etc/cookie-finder/web.env`):

```bash
COOKIE_FINDER_MOTION_ALERT_WEBHOOK=https://cookie-finder-motion-notify.<account>.workers.dev/notify
COOKIE_FINDER_MOTION_ALERT_SECRET=<same as PI_WEBHOOK_SECRET>
```

## Test

```bash
curl -X POST "https://…/notify" \
  -H "Authorization: Bearer $SECRET" \
  -H "Content-Type: application/json" \
  -d '{"message":"test","click_url":"https://cookie-finder.local/?view=motion-snapshots","thumbnail_jpeg_base64":"'$(base64 -i tiny.jpg | tr -d '\n')'","filename":"test.jpg"}'
```