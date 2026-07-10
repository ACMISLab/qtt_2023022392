/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5713
 * Dataset record id: teacher::codenet_e99612a24a324caf_simple_seed::grounded_direct_v1
 * sample_id: codenet_e99612a24a324caf_simple_seed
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
int simple_seed(const int *board, int rows, int cols) {
    int res = 0;
    for (int i = 0; i < cols; i++) {
        int surface = 0, back = 0;
        for (int j = 0; j < rows; j++) {
            if (board[j * cols + i]) {
                surface++;
            } else {
                back++;
            }
        }
        res += (surface > back) ? surface : back;
    }
    return res;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int simple_seed(const int *board, int rows, int cols) {
    if (cols <= 0 || rows <= 0) {
        return 0;
    }

    int32_t surface_counts[cols];
    for (int i = 0; i < cols;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - i));
        __riscv_vse32_v_i32m1(surface_counts + i, __riscv_vmv_v_x_i32m1(0, vl), vl);
        i += (int)vl;
    }

    for (int j = 0; j < rows; ++j) {
        const int32_t *rowp = (const int32_t *)(const void *)(board + (size_t)j * (size_t)cols);
        for (int i = 0; i < cols;) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - i));
            vint32m1_t v = __riscv_vle32_v_i32m1(rowp + i, vl);
            vbool32_t m = __riscv_vmsne_vx_i32m1_b32(v, 0, vl);
            vint32m1_t acc = __riscv_vle32_v_i32m1(surface_counts + i, vl);
            acc = __riscv_vadd_vx_i32m1_m(m, acc, 1, vl);
            __riscv_vse32_v_i32m1(surface_counts + i, acc, vl);
            i += (int)vl;
        }
    }

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)cols);
    vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vlmax);
    for (int i = 0; i < cols;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - i));
        vint32m1_t surface = __riscv_vle32_v_i32m1(surface_counts + i, vl);
        vint32m1_t vrows = __riscv_vmv_v_x_i32m1(rows, vl);
        vint32m1_t back = __riscv_vsub_vv_i32m1(vrows, surface, vl);
        vint32m1_t mx = __riscv_vmax_vv_i32m1(surface, back, vl);
        vsum = __riscv_vadd_vv_i32m1(vsum, mx, vl);
        i += (int)vl;
    }

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vsum, vzero, vlmax);
    return __riscv_vmv_x_s_i32m1_i32(vred);
}
