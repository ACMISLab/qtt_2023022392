/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6395
 * Dataset record id: teacher::codenet_a8bcc9de64ea464c_simple_seed::skeleton_first_v1
 * sample_id: codenet_a8bcc9de64ea464c_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
 * profile_bucket: mat2d_int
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
int simple_seed_sum(const int *field, int rows, int cols, int n) {
    int sum = 0;
    for (int i = 0; i < rows * cols; ++i) {
        int v = field[i];
        if (v == 0) {
            sum += 1;
        } else if (v > 0 && v < n) {
            sum += v + 1;
        }
    }
    return sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int simple_seed_sum(const int *field, int rows, int cols, int n)
{
    int total = rows * cols;
    if (total <= 0) return 0;

    size_t vlmax = __riscv_vsetvlmax_e32m1();
    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vacc = vzero;

    size_t i = 0;
    for (; i + vlmax <= (size_t)total; i += vlmax) {
        vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(field + i), vlmax);

        vbool32_t m0 = __riscv_vmseq_vx_i32m1_b32(v, 0, vlmax);
        vint32m1_t vcontrib0 = __riscv_vmerge_vxm_i32m1(vzero, 1, m0, vlmax);

        vbool32_t mgt0 = __riscv_vmsgt_vx_i32m1_b32(v, 0, vlmax);
        vbool32_t mltN = __riscv_vmslt_vx_i32m1_b32(v, n, vlmax);
        vint32m1_t vx1 = __riscv_vadd_vx_i32m1(v, 1, vlmax);
        vint32m1_t vterm1 = __riscv_vmerge_vvm_i32m1(vzero, vx1, mgt0, vlmax);
        vterm1 = __riscv_vmerge_vvm_i32m1(vzero, vterm1, mltN, vlmax);

        vint32m1_t vcontrib = __riscv_vadd_vv_i32m1(vcontrib0, vterm1, vlmax);
        vacc = __riscv_vadd_vv_i32m1(vacc, vcontrib, vlmax);
    }

    if (i < (size_t)total) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)total - i);
        vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(field + i), vl);

        vbool32_t m0 = __riscv_vmseq_vx_i32m1_b32(v, 0, vl);
        vint32m1_t vcontrib0 = __riscv_vmerge_vxm_i32m1(vzero, 1, m0, vl);

        vbool32_t mgt0 = __riscv_vmsgt_vx_i32m1_b32(v, 0, vl);
        vbool32_t mltN = __riscv_vmslt_vx_i32m1_b32(v, n, vl);
        vint32m1_t vx1 = __riscv_vadd_vx_i32m1(v, 1, vl);
        vint32m1_t vterm1 = __riscv_vmerge_vvm_i32m1(vzero, vx1, mgt0, vl);
        vterm1 = __riscv_vmerge_vvm_i32m1(vzero, vterm1, mltN, vl);

        vint32m1_t vcontrib = __riscv_vadd_vv_i32m1(vcontrib0, vterm1, vl);
        vacc = __riscv_vadd_vv_i32m1(vacc, vcontrib, vl);
    }

    vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
    int32_t sum = 0;
    __riscv_vse32_v_i32m1(&sum, vsum, 1);
    return (int)sum;
}
