/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2274
 * Dataset record id: teacher::codenet_52304eb340cde7a2_simple_seed::grounded_direct_v1
 * sample_id: codenet_52304eb340cde7a2_simple_seed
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
int update_max_num(int rows, int cols, const int *r, const int *a, int max_num) {
    int total = 0;
    for (int j = 0; j < cols; ++j) {
        int num = 0;
        for (int i = 0; i < rows; ++i) {
            int v = a[i * cols + j];
            if ((r[i] == -1 && v == 0) || (r[i] == 1 && v == 1)) {
                ++num;
            }
        }
        total += (num > rows / 2) ? num : (rows - num);
    }
    if (total > max_num) {
        max_num = total;
    }
    return max_num;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int update_max_num(int rows, int cols, const int *r, const int *a, int max_num)
{
    int total = 0;
    if (cols <= 0) {
        if (total > max_num) {
            max_num = total;
        }
        return max_num;
    }

    int half = rows / 2;
    size_t vlmax = __riscv_vsetvl_e32m1((size_t)cols);
    vint32m1_t vtotal = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int j = 0; j < cols; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - j));
        vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vl);

        for (int i = 0; i < rows; ++i) {
            int ri = r[i];
            if (ri == 1 || ri == -1) {
                const int32_t *ap = (const int32_t *)(a + (size_t)i * (size_t)cols + (size_t)j);
                vint32m1_t v = __riscv_vle32_v_i32m1(ap, vl);
                v = __riscv_vmul_vx_i32m1(v, 2, vl);
                v = __riscv_vadd_vx_i32m1(v, -1, vl);
                v = __riscv_vmul_vx_i32m1(v, ri, vl);
                vsum = __riscv_vadd_vv_i32m1(vsum, v, vl);
            } else {
                vsum = __riscv_vadd_vx_i32m1(vsum, -1, vl);
            }
        }

        vint32m1_t vnum = __riscv_vdiv_vx_i32m1(__riscv_vadd_vx_i32m1(vsum, rows, vl), 2, vl);
        vint32m1_t vrows_minus = __riscv_vrsub_vx_i32m1(vnum, rows, vl);
        vbool32_t m_gt = __riscv_vmsgt_vx_i32m1_b32(vnum, half, vl);
        vint32m1_t vsel = __riscv_vmerge_vvm_i32m1(vrows_minus, vnum, m_gt, vl);
        vtotal = __riscv_vadd_vv_i32m1(vtotal, vsel, vl);

        j += (int)vl;
    }

    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vtotal, __riscv_vmv_v_x_i32m1(0, vlmax), vlmax);
    total = __riscv_vmv_x_s_i32m1_i32(vred);

    if (total > max_num) {
        max_num = total;
    }
    return max_num;
}
