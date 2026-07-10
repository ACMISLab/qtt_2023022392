/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5697
 * Dataset record id: teacher::codenet_e84495ffdf1308ab_simple_seed::grounded_direct_v1
 * sample_id: codenet_e84495ffdf1308ab_simple_seed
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
int erase_and_fall_simple(int *m, int n) {
    int total = 0;
    int i = 0;
    while (i < n) {
        int sc = m[i];
        total += (sc > 0) ? sc : 0;
        m[i] = (sc > 0) ? 0 : sc;
        ++i;
    }
    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int erase_and_fall_simple(int *m, int n)
{
    if (n <= 0) return 0;

    int i = 0;
    size_t vlmax = __riscv_vsetvl_e32m1((size_t)n);
    vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vlmax);

    while (i < n) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));

        vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(m + i), vl);
        vbool32_t mpos = __riscv_vmsgt_vx_i32m1_b32(v, 0, vl);

        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t vout = __riscv_vmerge_vxm_i32m1(v, 0, mpos, vl);
        __riscv_vse32_v_i32m1((int32_t *)(m + i), vout, vl);

        vint32m1_t vpos = __riscv_vmerge_vvm_i32m1(vzero, v, mpos, vl);
        vsum = __riscv_vadd_vv_i32m1_tu(vsum, vsum, vpos, vl);

        i += (int)vl;
    }

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vtotal = __riscv_vredsum_vs_i32m1_i32m1(vsum, vzero, vlmax);
    int32_t total_s;
    __riscv_vse32_v_i32m1(&total_s, vtotal, __riscv_vsetvl_e32m1(1));
    return (int)total_s;
}
