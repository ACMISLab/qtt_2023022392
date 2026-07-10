/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5476
 * Dataset record id: teacher::codenet_d9caab1fa057f866_simple_seed::grounded_direct_v1
 * sample_id: codenet_d9caab1fa057f866_simple_seed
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
int count_columns_majority_zero(const int *all, int r, int c) {
    int out = 0;
    for (int j = 0; j < c; ++j) {
        int tmp = 0;
        for (int i = 0; i < r; ++i) {
            tmp += (all[i * c + j] == 0);
        }
        out += (tmp > (r - tmp)) ? tmp : (r - tmp);
    }
    return out;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_columns_majority_zero(const int *all, int r, int c)
{
    if (r <= 0 || c <= 0) {
        return 0;
    }

    int out = 0;
    for (int j = 0; j < c;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(c - j));

        vint32m1_t vcount = __riscv_vmv_v_x_i32m1(0, vl);
        const int *rowp = all + j;
        for (int i = 0; i < r; ++i) {
            vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)rowp, vl);
            vbool32_t mzero = __riscv_vmseq_vx_i32m1_b32(v, 0, vl);
            vcount = __riscv_vadd_vx_i32m1_m(mzero, vcount, 1, vl);
            rowp += c;
        }

        vint32m1_t vr = __riscv_vmv_v_x_i32m1(r, vl);
        vint32m1_t vother = __riscv_vsub_vv_i32m1(vr, vcount, vl);
        vint32m1_t vmajor = __riscv_vmax_vv_i32m1(vcount, vother, vl);

        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(vmajor, vzero, vl);
        int32_t chunk_sum = 0;
        __riscv_vse32_v_i32m1(&chunk_sum, vsum, 1);
        out += (int)chunk_sum;

        j += (int)vl;
    }

    return out;
}
