/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1682
 * Dataset record id: teacher::codenet_3bf678c7069cc3e0_simple_seed::grounded_direct_v1
 * sample_id: codenet_3bf678c7069cc3e0_simple_seed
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
int f(const int *a, int *b, int n, int d){
    int i = 0;
    int cnt = 0;
    while (i < n) {
        int v = a[i];
        cnt += (v < d);
        b[i] = v + d;
        ++i;
    }
    return cnt;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int f(const int *a, int *b, int n, int d)
{
    if (n <= 0) {
        return 0;
    }

    const int32_t *a32 = (const int32_t *)a;
    int32_t *b32 = (int32_t *)b;
    const int32_t d32 = (int32_t)d;

    size_t vl = __riscv_vsetvl_e32m1((size_t)n);
    if (vl >= 2) {
        const int vl_i = (int)vl;
        const int full_len = (n / vl_i) * vl_i;

        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t vcnt = vzero;

        for (int i = 0; i < full_len; i += vl_i) {
            vint32m1_t va = __riscv_vle32_v_i32m1(a32 + i, vl);
            vint32m1_t vb = __riscv_vadd_vx_i32m1(va, d32, vl);
            __riscv_vse32_v_i32m1(b32 + i, vb, vl);

            vbool32_t m_lt = __riscv_vmslt_vx_i32m1_b32(va, d32, vl);
            vint32m1_t vhit = __riscv_vmerge_vxm_i32m1(vzero, 1, m_lt, vl);
            vcnt = __riscv_vadd_vv_i32m1(vcnt, vhit, vl);
        }

        vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(vcnt, vzero, vl);
        int32_t cnt_vec = 0;
        __riscv_vse32_v_i32m1(&cnt_vec, vsum, 1);

        int cnt = (int)cnt_vec;
        for (int i = full_len; i < n; ++i) {
            int32_t v = a32[i];
            cnt += (v < d32);
            b32[i] = v + d32;
        }
        return cnt;
    }

    int cnt = 0;
    for (int i = 0; i < n; ++i) {
        int32_t v = a32[i];
        cnt += (v < d32);
        b32[i] = v + d32;
    }
    return cnt;
}
