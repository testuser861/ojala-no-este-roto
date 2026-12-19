import test from 'node:test';
import assert from 'node:assert/strict';
import {
  CachedHttpClient,
  ConcurrencyLimiter,
  RateLimitCoordinator,
  TtlLruCache,
  computeBackoffDelayMs,
  isRateLimitStatusOrText,
  isRetryableStatus,
  parseRetryAfterMs,
  type StorageLike,
} from './networkCache';
import { computeSha256, extractErrorRetryDelayMs, withServerRetry } from './serverRetryCache';

function createMemoryStorage(): StorageLike {
  const map = new Map<string, string>();
  return {
    getItem: (k) => map.get(k) ?? null,
    setItem: (k, v) => {
      map.set(k, v);
    },
    removeItem: (k) => {
      map.delete(k);
    },
  };
}

test('parseRetryAfterMs parses numeric seconds, HTTP dates, and clamps bounds', () => {
  assert.equal(parseRetryAfterMs('4', 1000), 4000);
  assert.equal(parseRetryAfterMs('1.5', 1000), 1500);
  assert.equal(parseRetryAfterMs('120', 1000, 30_000), 30_000);
  assert.equal(parseRetryAfterMs(null, 1000), null);
  assert.equal(parseRetryAfterMs('invalid', 1000), null);

  const now = Date.UTC(2026, 11, 18, 12, 0, 0);
  const futureDate = new Date(now + 7000).toUTCString();
  assert.equal(parseRetryAfterMs(futureDate, now), 7000);
});

test('computeBackoffDelayMs applies exponential growth, jitter, and respects Retry-After', () => {
  const d0 = computeBackoffDelayMs(0, { baseDelayMs: 500, jitterFactor: 0, rng: () => 0.5 });
  const d1 = computeBackoffDelayMs(1, { baseDelayMs: 500, jitterFactor: 0, rng: () => 0.5 });
  const d2 = computeBackoffDelayMs(2, { baseDelayMs: 500, jitterFactor: 0, rng: () => 0.5 });
  assert.equal(d0, 500);
  assert.equal(d1, 1000);
  assert.equal(d2, 2000);

  const honored = computeBackoffDelayMs(0, {
    baseDelayMs: 500,
    maxDelayMs: 15_000,
    retryAfterMs: 4200,
    jitterFactor: 0,
  });
  assert.equal(honored, 4200);
});

test('status and rate-limit detection handles 429, 503, and Rate Exceeded messages', () => {
  assert.equal(isRetryableStatus(429), true);
  assert.equal(isRetryableStatus(503), true);
  assert.equal(isRetryableStatus(404), false);
  assert.equal(isRateLimitStatusOrText(429), true);
  assert.equal(isRateLimitStatusOrText(500, 'Rate Exceeded by gateway'), true);
  assert.equal(isRateLimitStatusOrText(500, 'RESOURCE_EXHAUSTED: quota'), true);
  assert.equal(isRateLimitStatusOrText(400, 'Invalid input'), false);
});

test('TtlLruCache enforces TTL expiration and LRU eviction order', () => {
  let now = 10_000;
  const cache = new TtlLruCache<string>({ maxEntries: 2, defaultTtlMs: 1000, now: () => now });

  cache.set('a', '1');
  cache.set('b', '2');
  // Touch 'a' so 'b' becomes LRU
  assert.equal(cache.get('a'), '1');
  cache.set('c', '3');
  assert.equal(cache.get('b'), undefined);
  assert.equal(cache.get('a'), '1');
  assert.equal(cache.get('c'), '3');

  now += 1500;
  assert.equal(cache.get('a'), undefined);
  assert.equal(cache.size, 0);
});

test('ConcurrencyLimiter caps simultaneous active tasks', async () => {
  const limiter = new ConcurrencyLimiter(2);
  let active = 0;
  let maxActive = 0;

  const tasks = Array.from({ length: 6 }, (_, i) =>
    limiter.run(async () => {
      active++;
      maxActive = Math.max(maxActive, active);
      await new Promise((r) => setTimeout(r, 15));
      active--;
      return i;
    })
  );

  const results = await Promise.all(tasks);
  assert.deepEqual(results, [0, 1, 2, 3, 4, 5]);
  assert.equal(maxActive, 2);
});

test('CachedHttpClient coalesces concurrent requests, caches responses, and retries 429 with backoff', async () => {
  let now = 1000;
  const sleeps: number[] = [];
  const storage = createMemoryStorage();
  let callCount = 0;

  const fakeFetch: typeof fetch = async () => {
    callCount++;
    if (callCount <= 2) {
      return new Response('Rate Exceeded', {
        status: 429,
        headers: { 'Retry-After': '1' },
      });
    }
    return new Response(JSON.stringify({ ok: true, count: callCount }), {
      status: 200,
      headers: { 'Content-Type': 'application/json' },
    });
  };

  const client = new CachedHttpClient({
    fetchImpl: fakeFetch,
    storage,
    now: () => now,
    sleep: async (ms) => {
      sleeps.push(ms);
      now += ms;
    },
    rng: () => 0.5,
    enableCacheApi: false,
  });

  // Two concurrent callers share the exact same underlying retry sequence
  const [res1, res2] = await Promise.all([
    client.fetchJson<{ ok: boolean; count: number }>('/api/radio/stations', {
      storageKey: 'radio_test',
      ttlMs: 60_000,
      maxRetries: 3,
    }),
    client.fetchJson<{ ok: boolean; count: number }>('/api/radio/stations', {
      storageKey: 'radio_test',
      ttlMs: 60_000,
      maxRetries: 3,
    }),
  ]);

  assert.equal(callCount, 3);
  assert.equal(res1.data.ok, true);
  assert.equal(res2.data.count, 3);
  assert.equal(sleeps.length, 2);
  assert.ok(sleeps[0] >= 1000);

  // Subsequent call hits memory cache without calling fetch
  const res3 = await client.fetchJson<{ ok: boolean; count: number }>('/api/radio/stations', {
    storageKey: 'radio_test',
    ttlMs: 60_000,
  });
  assert.equal(res3.fromCache, true);
  assert.equal(res3.cacheLayer, 'memory');
  assert.equal(callCount, 3);

  // New client with empty memory reads from persistent localStorage cache
  const client2 = new CachedHttpClient({
    fetchImpl: fakeFetch,
    storage,
    now: () => now,
    enableCacheApi: false,
  });
  const res4 = await client2.fetchJson<{ ok: boolean; count: number }>('/api/radio/stations', {
    storageKey: 'radio_test',
    ttlMs: 60_000,
  });
  assert.equal(res4.fromCache, true);
  assert.equal(res4.cacheLayer, 'persistent');
  assert.equal(callCount, 3);
});

test('RateLimitCoordinator pauses new requests during active 429 cooldown', async () => {
  let now = 5000;
  let sleptMs = 0;
  const coord = new RateLimitCoordinator({
    now: () => now,
    sleep: async (ms) => {
      sleptMs += ms;
      now += ms;
    },
  });
  coord.notifyRateLimit(1500);
  assert.equal(coord.getRemainingCooldownMs(), 1500);
  await coord.waitIfCoolingDown();
  assert.equal(sleptMs, 1500);
  assert.equal(coord.getRemainingCooldownMs(), 0);
});

test('withServerRetry retries transient 429 Gemini errors and succeeds', async () => {
  let attempts = 0;
  const delays: number[] = [];
  const value = await withServerRetry(
    async () => {
      attempts++;
      if (attempts < 3) {
        const err = new Error('429 RESOURCE_EXHAUSTED: Rate Exceeded, retry in 1.2s');
        (err as Error & { status?: number }).status = 429;
        throw err;
      }
      return 'analyzed-ok';
    },
    {
      maxRetries: 3,
      baseDelayMs: 500,
      sleep: async (ms) => {
        delays.push(ms);
      },
      rng: () => 0.5,
    }
  );
  assert.equal(value, 'analyzed-ok');
  assert.equal(attempts, 3);
  assert.equal(delays.length, 2);
  assert.ok(delays[0] >= 1200);
  assert.equal(extractErrorRetryDelayMs(new Error('retry in 2s')), 2000);
  assert.equal(computeSha256('caldas').length, 64);
});
