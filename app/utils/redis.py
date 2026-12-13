import math
import hashlib
from redis.exceptions import RedisError
from fastapi import HTTPException, Request
from app.utils.logger import structured_logger

logger = structured_logger("redis")

TOKEN_BUCKET_LUA = """
local key = KEYS[1]
local capacity = tonumber(ARGV[1])
local refil_rate = tonumber(ARGV[2])

local time = redis.call("TIME")
local now = tonumber(time[1]) * 1000 + math.floor(tonumber(time[2]) / 1000)

local state= redis.call("HMGET", key, "tokens", "updated_at")

local tokens= tonumber(state[1]) or capacity
local last_updated = tonumber(state[2]) or now

local elapsed = math.max(0, now - last_updated)

tokens = math.min(capacity, tokens + elapsed * refil_rate)

local allowed = 0
local retry_after = 0

if tokens >= 1 then
    tokens  = tokens - 1
    allowed = 1
else
    retry_after = math.ceil((1 - tokens) / refil_rate)
end

redis.call("HSET", key, "tokens", tokens, "updated_at", now)

local ttl = math.ceil(capacity / refil_rate * 2)

redis.call("PEXPIRE", key, ttl)

return {allowed, math.floor(tokens), retry_after}
"""


async def check_rate_limit(
    redis, client_id, capacity: int = 3, refill_per_second: float = 1 / 6
):
    if capacity <= 0 or refill_per_second <= 0:
        raise ValueError("Invalid rate limiter configuration")
    hashed_id = hashlib.sha256(client_id.encode()).hexdigest()

    key = f"signalvisionratelimit:{hashed_id}"

    try:
        allowed, remaining, retry_ms = await redis.eval(
            TOKEN_BUCKET_LUA,
            1,
            key,
            capacity,
            refill_per_second / 1000,
        )
        return bool(allowed), int(remaining), int(retry_ms)
    except RedisError:
        logger.warning(
            "Rate limiter Redis unavailable; failing open", extra={"key": key}
        )
        return True, capacity, 0


async def inference_rate_limit(request: Request):
    redis = request.app.state.redis
    client_ip = request.client.host if request.client else "unknown"

    allowed, remaining, retry_ms = await check_rate_limit(redis, client_ip)

    if not allowed:
        raise HTTPException(
            status_code=429,
            detail="inference rate limit exceeded",
            headers={
                "Retry-After": str(max(1, math.ceil(retry_ms / 1000))),
                "X-RateLimit-Limit": "10",
                "X-RateLimit-Remaining": "0",
            },
        )
