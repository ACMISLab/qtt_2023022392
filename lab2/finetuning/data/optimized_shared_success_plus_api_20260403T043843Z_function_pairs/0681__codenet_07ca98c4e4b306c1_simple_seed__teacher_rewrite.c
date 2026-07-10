/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0681
 * Dataset record id: teacher::codenet_07ca98c4e4b306c1_simple_seed::grounded_direct_v1
 * sample_id: codenet_07ca98c4e4b306c1_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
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
void init_source_state(long long *d, int maxn, int src, int *queue, int *inq) {
    long long inf = 0x3f3f3f3f3f3f3f3fLL;
    int i = 0;
    while (i < maxn) {
        d[src * maxn + i] = inf;
        i++;
    }
    d[src * maxn + src] = 0LL;
    queue[0] = src;
    inq[src] = 1;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void init_source_state(long long *d, int maxn, int src, int *queue, int *inq)
{
    const long long inf = 0x3f3f3f3f3f3f3f3fLL;
    const long long base_off = (long long)src * (long long)maxn;
    long long *row = d + base_off;

    for (int i = 0; i < maxn; ) {
        size_t vl = __riscv_vsetvl_e64m1((size_t)(maxn - i));
        vint64m1_t v = __riscv_vmv_v_x_i64m1((int64_t)inf, vl);
        __riscv_vse64_v_i64m1((int64_t *)(row + i), v, vl);
        i += (int)vl;
    }

    row[src] = 0LL;
    queue[0] = src;
    inq[src] = 1;
}
