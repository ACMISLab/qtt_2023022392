/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6402
 * Dataset record id: teacher::codenet_b66fff207bc642cb_simple_seed::skeleton_first_v1
 * sample_id: codenet_b66fff207bc642cb_simple_seed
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
int count_positive_digits(const int *tmp, int *out, int n) {
    int i = 0;
    int count = 0;
    while (i < n) {
        int v = tmp[i];
        int y = v > 0 ? v : 0;
        out[i] = y;
        count += y > 0;
        ++i;
    }
    return count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_positive_digits(const int *tmp, int *out, int n)
{
    if (n <= 0) {
        return 0;
    }

    const size_t vlmax = __riscv_vsetvlmax_e32m1();
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

    size_t i = 0;
    for (; i + vlmax <= (size_t)n; i += vlmax) {
        vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(tmp + i), vlmax);
        vint32m1_t yv = __riscv_vmax_vx_i32m1(v, 0, vlmax);
        __riscv_vse32_v_i32m1((int32_t *)(out + i), yv, vlmax);

        vbool32_t mpos = __riscv_vmsgt_vx_i32m1_b32(v, 0, vlmax);
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
        vint32m1_t vpos1 = __riscv_vmerge_vxm_i32m1(vzero, 1, mpos, vlmax);
        vacc = __riscv_vadd_vv_i32m1(vacc, vpos1, vlmax);
    }

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
    int count = (int)__riscv_vmv_x_s_i32m1_i32(vred);

    for (int j = (int)i; j < n; ++j) {
        int v = tmp[j];
        int y = v > 0 ? v : 0;
        out[j] = y;
        count += y > 0;
    }

    return count;
}
