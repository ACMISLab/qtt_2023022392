/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5671
 * Dataset record id: teacher::codenet_e6addf8f4fda3311_simple_seed::grounded_direct_v1
 * sample_id: codenet_e6addf8f4fda3311_simple_seed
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
int strike_out_stride(int *p, int n, int base)
{
    int changed = 0;
    for (int j = base * base; j <= n; j += base) {
        int old = p[j];
        changed += (old != 0);
        p[j] = 0;
    }
    return changed;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int strike_out_stride(int *p, int n, int base)
{
    int changed = 0;

    if (base == 0) {
        return 0;
    }

    long long start_ll = (long long)base * (long long)base;
    if (start_ll > (long long)n) {
        return 0;
    }
    if (start_ll < 0) {
        return 0;
    }

    long long total = ((long long)n - start_ll) / (long long)base + 1;
    ptrdiff_t stride_bytes = (ptrdiff_t)base * (ptrdiff_t)sizeof(int);
    size_t vlmax = __riscv_vsetvl_e32m1((size_t)total);
    vint32m1_t z = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (long long t = 0; t < total; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(total - t));
        int *ptr = p + (int)start_ll + (int)(t * (long long)base);

        vint32m1_t v = __riscv_vlse32_v_i32m1((const int32_t *)ptr, stride_bytes, vl);
        vbool32_t nz = __riscv_vmsne_vx_i32m1_b32(v, 0, vl);
        changed += (int)__riscv_vcpop_m_b32(nz, vl);

        __riscv_vsse32_v_i32m1((int32_t *)ptr, stride_bytes, z, vl);

        t += (long long)vl;
    }

    return changed;
}
