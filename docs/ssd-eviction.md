# Leave room for bursts of SSD cache writes

By default, each save makes room only for the incoming block. To start
LRU eviction earlier, set this environment variable before starting oMLX:

```sh
export OMLX_SSD_EVICTION_WATERMARKS=0.90,0.85
```

The values are fractions of the effective cache budget, not of disk capacity.
Use `high,low` with `0 < low < high <= 1`. Invalid pairs log a warning and
keep the default behavior. Unset the variable and restart to disable it.

For a 100 GiB budget, a save projected to exceed 90 GiB starts a cycle
that aims for 85 GiB including the incoming block. The existing per-save
unlink cap still applies: subsequent saves in the same directory continue
the cycle. A block larger than the low target uses normal eviction instead.
This trades retained history for headroom. It neither reserves physical
space nor runs cleanup while idle.
