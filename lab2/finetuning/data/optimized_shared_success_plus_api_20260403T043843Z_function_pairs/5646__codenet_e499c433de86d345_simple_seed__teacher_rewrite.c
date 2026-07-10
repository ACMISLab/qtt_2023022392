/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5646
 * Dataset record id: teacher::codenet_e499c433de86d345_simple_seed::grounded_direct_v1
 * sample_id: codenet_e499c433de86d345_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
 * profile_bucket: vec1d_int
 *
 * The scalar implementation is kept in a disabled block so this file
 * can still be opened or compiled with only the active RVV function visible.
 */

#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>
#include <math.h>
#include <riscv_vector.h>

/* ===== Scalar function from the prompt ===== */
#if 0
int finalize_last_range_copy(const long long *restrict v,
                             long long n,
                             long long i,
                             long long begin,
                             long long *restrict end,
                             long long *restrict sub)
{
    if (i == n - 1) {
        const long long stop = i + 1;
        *end = stop;
        for (long long j = begin; j < stop; ++j) {
            sub[j - begin] = v[j];
        }
        return 1;
    }
    return 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int finalize_last_range_copy(const long long *restrict v,
                             long long n,
                             long long i,
                             long long begin,
                             long long *restrict end,
                             long long *restrict sub)
{
    if (i == n - 1) {
        const long long stop = i + 1;
        *end = stop;

        const int64_t *src = (const int64_t *)v + begin;
        int64_t *dst = (int64_t *)sub;
        long long len = stop - begin;

        for (long long off = 0; off < len;) {
            size_t vl = __riscv_vsetvl_e64m1((size_t)(len - off));
            vint64m1_t vv = __riscv_vle64_v_i64m1(src + off, vl);
            __riscv_vse64_v_i64m1(dst + off, vv, vl);
            off += (long long)vl;
        }

        return 1;
    }
    return 0;
}
