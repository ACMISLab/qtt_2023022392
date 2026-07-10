/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3001
 * Dataset record id: teacher::codenet_6f6a12ac18464af7_simple_seed::grounded_direct_v1
 * sample_id: codenet_6f6a12ac18464af7_simple_seed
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
int sieve_zero_stride_count(int *flags, int limit, int step) {
    int changed = 0;
    for (int j = step + step; j < limit; j += step) {
        int old = flags[j];
        flags[j] = 0;
        changed += (old != 0);
    }
    return changed;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int sieve_zero_stride_count(int *flags, int limit, int step)
{
    int changed = 0;
    int start = step + step;
    if (step <= 0 || start >= limit) {
        return 0;
    }

    long long last = (long long)limit - 1LL - (long long)start;
    int count = (int)(last / (long long)step + 1LL);

    const int32_t *base_src = (const int32_t *)flags + start;
    int32_t *base_dst = (int32_t *)flags + start;
    ptrdiff_t byte_stride = (ptrdiff_t)step * (ptrdiff_t)sizeof(int32_t);

    for (int i = 0; i < count; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(count - i));
        const int32_t *p = base_src + (ptrdiff_t)i * (ptrdiff_t)step;

        vint32m1_t vold = __riscv_vlse32_v_i32m1(p, byte_stride, vl);
        vbool32_t m_nz = __riscv_vmsne_vx_i32m1_b32(vold, 0, vl);
        changed += (int)__riscv_vcpop_m_b32(m_nz, vl);

        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vsse32_v_i32m1(base_dst + (ptrdiff_t)i * (ptrdiff_t)step, byte_stride, vzero, vl);

        i += (int)vl;
    }

    return changed;
}
