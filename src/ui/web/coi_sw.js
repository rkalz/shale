// Cross-Origin-Isolation Service Worker for static hosts (such as GitHub Pages) that do not allow
// custom HTTP response headers. Injects COOP/COEP/CORP on same-origin responses to unlock
// unquantized 5us performance.now() kernel profiling and SharedArrayBuffer support.
self.addEventListener('install', () => {
  self.skipWaiting();
});

self.addEventListener('activate', (event) => {
  event.waitUntil(self.clients.claim());
});

self.addEventListener('fetch', (event) => {
  const req = event.request;
  if (req.cache === 'only-if-cached' && req.mode !== 'same-origin') return;
  let sameOrigin = false;
  try {
    sameOrigin = new URL(req.url).origin === self.location.origin;
  } catch {
    return;
  }
  if (!sameOrigin) return;

  event.respondWith(
    fetch(req).then((res) => {
      if (res.status === 0 || res.status === 204 || res.status === 205 || res.status === 304) {
        return res;
      }
      const headers = new Headers(res.headers);
      headers.set('Cross-Origin-Opener-Policy', 'same-origin');
      headers.set('Cross-Origin-Embedder-Policy', 'require-corp');
      headers.set('Cross-Origin-Resource-Policy', 'same-origin');
      return new Response(res.body, {
        status: res.status,
        statusText: res.statusText,
        headers,
      });
    }),
  );
});
