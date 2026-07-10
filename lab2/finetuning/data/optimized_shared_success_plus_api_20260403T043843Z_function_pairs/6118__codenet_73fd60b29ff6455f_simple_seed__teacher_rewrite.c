/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6118
 * Dataset record id: teacher::codenet_73fd60b29ff6455f_simple_seed::whitelist_strict_v1
 * sample_id: codenet_73fd60b29ff6455f_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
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
int sum_majority_columns(const int *buf, int rows, int cols) {
    int total = 0;
    for (int c = 0; c < cols; c++) {
        int ones = 0;
        int r = 0;
        while (r < rows) {
            ones += (*(buf + r * cols + c) == 1);
            r++;
        }
        total += (ones * 2 > rows) ? ones : 0;
    }
    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int sum_majority_columns(const int *buf, int rows, int cols) {
    if (cols <= 0) {
        return 0;
    }

    const size_t vlmax = __riscv_vsetvlmax_e32m1();
    vint32m1_t vtotal = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (size_t c = 0; c < (size_t)cols;) {
        const size_t vl = __riscv_vsetvl_e32m1((size_t)cols - c);
        vint32m1_t vones = __riscv_vmv_v_x_i32m1(0, vl);

        for (int r = 0; r < rows; r++) {
            const int *rowptr = buf + (size_t)r * (size_t)cols + c;
            const vint32m1_t v = __riscv_vle32_v_i32m1(rowptr, vl);
            const vbool32_t m = __riscv_vmseq_vx_i32m1_b32(v, 1, vl);
            vones = __riscv_vadd_vx_i32m1_m(m, vones, 1, vl);
        }

        const vint32m1_t vtwice = __riscv_vmul_vx_i32m1(vones, 2, vl);
        const vbool32_t mmajor = __riscv_vmsgt_vx_i32m1_b32(vtwice, rows, vl);
        vtotal = __riscv_vadd_vv_i32m1_m(mmajor, vtotal, vones, vl);

        c += vl;
    }

    const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    const vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vtotal, vzero, vlmax);
    return __riscv_vmv_x_s_i32m1_i32(vred);
}
