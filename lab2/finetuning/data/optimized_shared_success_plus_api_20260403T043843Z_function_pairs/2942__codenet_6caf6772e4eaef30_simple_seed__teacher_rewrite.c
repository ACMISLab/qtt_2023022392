/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2942
 * Dataset record id: teacher::codenet_6caf6772e4eaef30_simple_seed::grounded_direct_v1
 * sample_id: codenet_6caf6772e4eaef30_simple_seed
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
int normalize_columns_binary(int *mp, int r, int c)
{
    int flips = 0;
    for (int j = 0; j < c; ++j) {
        int ones = 0;
        for (int i = 0; i < r; ++i) {
            if (mp[i * c + j] != 0) {
                ones++;
            }
        }
        if (ones * 2 < r) {
            for (int i = 0; i < r; ++i) {
                int idx = i * c + j;
                mp[idx] = mp[idx] ? 0 : 1;
                flips++;
            }
        }
    }
    return flips;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int normalize_columns_binary(int *mp, int r, int c)
{
    if (r <= 0 || c <= 0) {
        return 0;
    }

    int flips = 0;

    for (int j = 0; j < c;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(c - j));
        vint32m1_t count_nz = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);

        for (int i = 0; i < r; ++i) {
            const int32_t *row = (const int32_t *)(mp + i * c + j);
            vint32m1_t v = __riscv_vle32_v_i32m1(row, vl);
            vbool32_t nz = __riscv_vmsne_vx_i32m1_b32(v, 0, vl);
            vint32m1_t ones = __riscv_vmerge_vxm_i32m1(vzero, 1, nz, vl);
            count_nz = __riscv_vadd_vv_i32m1(count_nz, ones, vl);
        }

        vint32m1_t twice = __riscv_vadd_vv_i32m1(count_nz, count_nz, vl);
        vbool32_t flip_mask = __riscv_vmslt_vx_i32m1_b32(twice, r, vl);

        size_t flip_cols = __riscv_vcpop_m_b32(flip_mask, vl);
        if (flip_cols) {
            flips += (int)(flip_cols * (size_t)r);

            for (int i = 0; i < r; ++i) {
                int32_t *row = (int32_t *)(mp + i * c + j);
                vint32m1_t x = __riscv_vle32_v_i32m1((const int32_t *)row, vl);
                vbool32_t is_zero = __riscv_vmseq_vx_i32m1_b32(x, 0, vl);
                vint32m1_t y = __riscv_vmerge_vxm_i32m1(vzero, 1, is_zero, vl);
                __riscv_vse32_v_i32m1_m(flip_mask, row, y, vl);
            }
        }

        j += (int)vl;
    }

    return flips;
}
