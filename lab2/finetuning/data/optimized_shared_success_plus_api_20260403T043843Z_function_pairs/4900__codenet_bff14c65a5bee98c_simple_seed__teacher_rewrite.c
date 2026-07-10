/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4900
 * Dataset record id: teacher::codenet_bff14c65a5bee98c_simple_seed::grounded_direct_v1
 * sample_id: codenet_bff14c65a5bee98c_simple_seed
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
void majority_fill_columns(int h, int w, int temp[h][w]) {
    for (int j = 0; j < w; j++) {
        int count = 0;
        for (int i = 0; i < h; i++) {
            if (temp[i][j]) {
                count++;
            }
        }
        if (count > h / 2) {
            for (int i = 0; i < h; i++) {
                temp[i][j] = 1;
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void majority_fill_columns(int h, int w, int temp[h][w])
{
    if (h <= 0 || w <= 0) {
        return;
    }

    const int threshold = h / 2;
    int32_t *base = (int32_t *)&temp[0][0];
    const size_t w_sz = (size_t)w;

    for (size_t j = 0; j < w_sz;) {
        const size_t vl = __riscv_vsetvl_e32m1(w_sz - j);
        vint32m1_t counts = __riscv_vmv_v_x_i32m1(0, vl);

        for (int i = 0; i < h; i++) {
            int32_t *rowp = base + (size_t)i * w_sz + j;
            vint32m1_t v = __riscv_vle32_v_i32m1(rowp, vl);
            vbool32_t nz = __riscv_vmsne_vx_i32m1_b32(v, 0, vl);
            counts = __riscv_vadd_vx_i32m1_m(nz, counts, 1, vl);
        }

        vbool32_t maj = __riscv_vmsgt_vx_i32m1_b32(counts, threshold, vl);
        if (__riscv_vcpop_m_b32(maj, vl) != 0) {
            const vint32m1_t ones = __riscv_vmv_v_x_i32m1(1, vl);
            for (int i = 0; i < h; i++) {
                int32_t *rowp = base + (size_t)i * w_sz + j;
                __riscv_vse32_v_i32m1_m(maj, rowp, ones, vl);
            }
        }

        j += vl;
    }
}
