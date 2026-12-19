import crypto from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';
import {
  computeBackoffDelayMs,
  isRateLimitStatusOrText,
  isRetryableStatus,
  parseRetryAfterMs,
} from './networkCache.ts';

export function computeSha256(input: string | Buffer): string {
  return crypto.createHash('sha256').update(input).digest('hex');
}

export function extractErrorStatus(err: unknown): number | null {
  if (!err || typeof err !== 'object') return null;
  const anyErr = err as Record<string, unknown>;
  if (typeof anyErr.status === 'number') return anyErr.status;
  if (typeof anyErr.code === 'number') return anyErr.code;
  if (typeof anyErr.statusCode === 'number') return anyErr.statusCode;
  if (anyErr.cause && typeof anyErr.cause === 'object') {
    return extractErrorStatus(anyErr.cause);
  }
  return null;
}

export function extractErrorRetryDelayMs(err: unknown, nowMs = Date.now()): number | null {
  if (!err || typeof err !== 'object') return null;
  const anyErr = err as Record<string, unknown>;
  const headers = anyErr.headers as { get?: (k: string) => string | null } | Record<string, unknown> | undefined;
  if (headers) {
    const raw =
      typeof (headers as { get?: (k: string) => string | null }).get === 'function'
        ? (headers as { get: (k: string) => string | null }).get('retry-after')
        : (headers as Record<string, unknown>)['retry-after'];
    if (typeof raw === 'string') {
      const parsed = parseRetryAfterMs(raw, nowMs);
      if (parsed !== null) return parsed;
    }
  }
  const message = err instanceof Error ? err.message : String(err);
  const match = message.match(/retry(?:\s+in|\s+after)?\s+(\d+(?:\.\d+)?)\s*(ms|s|sec|seconds)?/i);
  if (match) {
    const val = Number(match[1]);
    if (Number.isFinite(val) && val > 0) {
      const unit = (match[2] ?? 's').toLowerCase();
      return unit === 'ms' ? Math.round(val) : Math.round(val * 1000);
    }
  }
  return null;
}

export interface ServerRetryOptions {
  maxRetries?: number;
  baseDelayMs?: number;
  maxDelayMs?: number;
  sleep?: (ms: number) => Promise<void>;
  rng?: () => number;
  now?: () => number;
  onRetry?: (info: { attempt: number; delayMs: number; status: number | null; message: string }) => void;
}

export async function withServerRetry<T>(
  fn: () => Promise<T>,
  options: ServerRetryOptions = {}
): Promise<T> {
  const maxRetries = Math.max(0, Math.floor(options.maxRetries ?? 3));
  const baseDelayMs = Math.max(100, options.baseDelayMs ?? 1000);
  const maxDelayMs = Math.max(baseDelayMs, options.maxDelayMs ?? 20_000);
  const sleep = options.sleep ?? ((ms: number) => new Promise<void>((r) => setTimeout(r, ms)));
  const now = options.now ?? (() => Date.now());

  let attempt = 0;
  while (true) {
    attempt++;
    try {
      return await fn();
    } catch (err) {
      const status = extractErrorStatus(err);
      const message = err instanceof Error ? err.message : String(err);
      const rateLimited = isRateLimitStatusOrText(status, message);
      const retryable =
        rateLimited || (status !== null && isRetryableStatus(status)) || /ECONNRESET|ETIMEDOUT|fetch failed/i.test(message);

      if (!retryable || attempt > maxRetries) {
        throw err;
      }

      const retryAfterMs = extractErrorRetryDelayMs(err, now());
      const delayMs = computeBackoffDelayMs(attempt - 1, {
        baseDelayMs: rateLimited ? Math.max(baseDelayMs, 1200) : baseDelayMs,
        maxDelayMs,
        retryAfterMs,
        rng: options.rng,
      });
      options.onRetry?.({ attempt, delayMs, status, message });
      await sleep(delayMs);
    }
  }
}

export function getLatestMtimeMs(targetPath: string): number {
  if (!fs.existsSync(targetPath)) return 0;
  const stat = fs.statSync(targetPath);
  if (!stat.isDirectory()) {
    return stat.mtimeMs;
  }
  let latest = stat.mtimeMs;
  const entries = fs.readdirSync(targetPath, { withFileTypes: true });
  for (const entry of entries) {
    if (entry.name.startsWith('.') || entry.name === 'node_modules' || entry.name === 'dist') {
      continue;
    }
    const full = path.join(targetPath, entry.name);
    const childMtime = getLatestMtimeMs(full);
    if (childMtime > latest) {
      latest = childMtime;
    }
  }
  return latest;
}

export function isDistBundleStale(rootDir: string): boolean {
  const distIndex = path.join(rootDir, 'dist', 'index.html');
  if (!fs.existsSync(distIndex)) {
    return true;
  }
  const distMtime = fs.statSync(distIndex).mtimeMs;
  const watched = [
    path.join(rootDir, 'src'),
    path.join(rootDir, 'index.html'),
    path.join(rootDir, 'vite.config.ts'),
    path.join(rootDir, 'package.json'),
  ];
  for (const item of watched) {
    if (getLatestMtimeMs(item) > distMtime) {
      return true;
    }
  }
  return false;
}
