"""Fail closed before a pooled sparse CPU allocation would exceed a fixed budget."""
import weakref


def cap(mib):
    from sparse_pool_cache import PooledChunkGroupCache as Pool
    from sparse_pool_cache import _HEADROOM_SLOTS, _MIN_SLOTS, _PADDED
    before=Pool._reserve
    if hasattr(before,"bounded_mib"):
        raise RuntimeError("Use a single bounded reader per process")
    live=weakref.WeakSet()
    peak=0
    def total():
        return sum(p.pool.numel()*p.pool.element_size() for p in live)
    def limit(self,slots):
        nonlocal peak
        live.add(self)
        count=len(self.pool)
        if slots>count:
            bound=max(slots+slots//4+_HEADROOM_SLOTS,count+count//4,_MIN_SLOTS)
            budget=total()+int(bound*self.n_channels*_PADDED**3)
            peak=max(peak,budget)
            if budget>mib*1024**2:
                raise MemoryError(f"Concurrent sparse pool allocations would require {budget} bytes")
        return before(self,slots)
    limit.bounded_mib=mib
    Pool._reserve=limit
    return lambda:dict(max_live_bytes=peak,current_bytes=total(),cap_mib=mib)
