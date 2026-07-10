/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5271
 * Dataset record id: teacher::codenet_d192067aaff98083_variant_a::grounded_direct_v1
 * sample_id: codenet_d192067aaff98083_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_retry_fission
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
int count_Prime_Numbers(const int *arr, int n, int p) {
    int i = 0;
    int count = 0;
    if (arr == 0 || n <= 0 || p <= 1) {
        return 0;
    }
    while (i < n) {
        int num = *(arr + i);
        if (num < 0) {
            num = -num;
        }
        while (num > 0 && num % p == 0) {
            count++;
            num /= p;
        }
        i++;
    }
    return count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_Prime_Numbers(const int *arr, int n, int p)
{
    if (arr == 0 || n <= 0 || p <= 1) return 0;

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)n);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);
    const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));

        vint32m1_t vx = __riscv_vle32_v_i32m1((const int32_t *)(arr + i), vl);
        vint32m1_t vneg = __riscv_vneg_v_i32m1(vx, vl);
        vint32m1_t vnum = __riscv_vmax_vv_i32m1(vx, vneg, vl);
        vint32m1_t vcnt = __riscv_vmv_v_x_i32m1(0, vl);

        for (int iter = 0; iter < 31; ++iter) {
            vbool32_t m_nonzero = __riscv_vmsne_vx_i32m1_b32(vnum, 0, vl);
            vint32m1_t vrem = __riscv_vrem_vx_i32m1(vnum, p, vl);
            vbool32_t m_div = __riscv_vmseq_vx_i32m1_b32(vrem, 0, vl);
            vbool32_t m = __riscv_vmand_mm_b32(m_nonzero, m_div, vl);

            vcnt = __riscv_vadd_vx_i32m1_m(m, vcnt, 1, vl);
            vint32m1_t vdiv = __riscv_vdiv_vx_i32m1(vnum, p, vl);
            vnum = __riscv_vmerge_vvm_i32m1(vnum, vdiv, m, vl);
        }

        vacc = __riscv_vadd_vv_i32m1(vacc, vcnt, vl);
        i += (int)vl;
    }

    vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
    return __riscv_vmv_x_s_i32m1_i32(vsum);
}
