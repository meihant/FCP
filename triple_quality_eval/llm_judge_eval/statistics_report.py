"""Design-based passage means and sampling confidence intervals."""
import math
import statistics
from collections import defaultdict

def estimate(rows, scores, metric):
    """Return the original-shard-weighted mean and sampling interval for complete inputs."""
    strata = defaultdict(list)
    for row in rows:
        if row['id'] not in scores:
            return None
        strata[row['shard_id']].append((row,scores[row['id']][metric]))
    population = sum(group[0][0]['shard_population'] for group in strata.values())
    mean, variance, components = 0., 0., []
    for shard, group in sorted(strata.items()):
        size = group[0][0]['shard_population']
        n = group[0][0]['shard_sample_size']
        assert len(group) == n and n >= 2
        values = [value for _,value in group]
        weight = size/population
        # Eligible shard sizes are unknown after empty-field exclusions.
        # Use a conservative variance without finite-population correction.
        v = weight**2 * statistics.variance(values)/n
        mean += weight*statistics.mean(values)
        variance += v
        components.append(dict(shard_id=shard,population=size,n=n,mean=statistics.mean(values)))
    half = 1.96*math.sqrt(variance)
    return dict(mean=mean,standard_error=math.sqrt(variance),
        ci95=[max(0.,mean-half),min(1.,mean+half)],
        ci_method='Normal approximation for original-shard-weighted conditional means, without finite-population correction. Eligible shard sizes are unknown; excludes systematic judge error.',
        strata=components)
