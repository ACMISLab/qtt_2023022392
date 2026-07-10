/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1303
 * Dataset record id: teacher::codenet_2e6a7fe78d133f3b_simple_seed::grounded_direct_v1
 * sample_id: codenet_2e6a7fe78d133f3b_simple_seed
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
int find_insert_pos_simple(const int *p, int c, int num) {
    int i = 0;
    int pos = 0;
    while (i < c) {
        pos += (p[i] < num);
        i++;
    }
    return pos;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int find_insert_pos_simple(const int *p, int c, int num)
{
    if (c <= 0) {
        return 0;
    }

    const size_t vlmax = __riscv_vsetvl_e32m1((size_t)c);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

    int i = 0;
    while (i < c) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(c - i));
        vint32m1_t v = __riscv_vle32_v_i32m1(p + i, vl);
        vbool32_t lt = __riscv_vmslt_vx_i32m1_b32(v, num, vl);

        vint32m1_t zeros = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t ones = __riscv_vmv_v_x_i32m1(1, vl);
        vint32m1_t inc = __riscv_vmerge_vvm_i32m1(zeros, ones, lt, vl);
        vacc = __riscv_vadd_vv_i32m1(vacc, inc, vl);

        i += (int)vl;
    }

    vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(vacc, __riscv_vmv_v_x_i32m1(0, 1), vlmax);
    return __riscv_vmv_x_s_i32m1_i32(red);
}
