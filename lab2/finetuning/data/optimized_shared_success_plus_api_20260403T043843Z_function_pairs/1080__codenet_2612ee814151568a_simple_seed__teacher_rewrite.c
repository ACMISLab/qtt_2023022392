/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1080
 * Dataset record id: teacher::codenet_2612ee814151568a_simple_seed::grounded_direct_v1
 * sample_id: codenet_2612ee814151568a_simple_seed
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
void build_prime_prefix(const int *isP, int *k, int n) {
    int count = 0;
    for (int i = 0; i < n; ++i) {
        count += (i >= 2) && (isP[i] != 0);
        k[i] = count;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void build_prime_prefix(const int *isP, int *k, int n)
{
    int count = 0;

    if (n <= 0) return;
    k[0] = 0;
    if (n == 1) return;
    k[1] = 0;
    if (n == 2) return;

    for (int i = 2; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));

        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t v_isP = __riscv_vle32_v_i32m1((const int32_t *)(isP + i), vl);

        vbool32_t m_nz = __riscv_vmsne_vx_i32m1_b32(v_isP, 0, vl);
        vint32m1_t v_inc = __riscv_vmerge_vxm_i32m1(vzero, 1, m_nz, vl);

        vint32m1_t v_scan = v_inc;
        for (size_t off = 1; off < vl; off <<= 1) {
            vint32m1_t v_shift = __riscv_vslideup_vx_i32m1(vzero, v_scan, off, vl);
            v_scan = __riscv_vadd_vv_i32m1(v_scan, v_shift, vl);
        }

        vint32m1_t v_out = __riscv_vadd_vx_i32m1(v_scan, (int32_t)count, vl);
        __riscv_vse32_v_i32m1((int32_t *)(k + i), v_out, vl);

        const vint32m1_t v_last = __riscv_vslidedown_vx_i32m1(v_out, (size_t)(vl - 1), vl);
        count = (int)__riscv_vmv_x_s_i32m1_i32(v_last);

        i += (int)vl;
    }
}
