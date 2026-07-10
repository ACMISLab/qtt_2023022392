/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0850
 * Dataset record id: teacher::codenet_143998395d182a10_simple_seed::grounded_direct_v1
 * sample_id: codenet_143998395d182a10_simple_seed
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
void tab_pol(int *pol, const int *py, int n) {
    int step = py[0];
    if (step <= 0) step = 1;
    pol[0] = 0;
    for (int i = 1; i < n; ++i) {
        int q = i / step;
        int r = i - q * step;
        pol[i] = q + (r != 0);
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void tab_pol(int *pol, const int *py, int n)
{
    int step = py[0];
    if (step <= 0)
        step = 1;

    pol[0] = 0;

    int i = 1;
    int q = 1;
    long long boundary = (long long)step;
    const long long n_last = (long long)n - 1;

    while (i < n) {
        long long block_end = boundary;
        if (block_end > n_last)
            block_end = n_last;

        long long block_count = block_end - (long long)i + 1;
        while (block_count > 0) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)block_count);
            vint32m1_t vq = __riscv_vmv_v_x_i32m1((int32_t)q, vl);
            __riscv_vse32_v_i32m1((int32_t *)(pol + i), vq, vl);
            i += (int)vl;
            block_count -= (long long)vl;
        }

        q += 1;
        boundary += (long long)step;
    }
}
