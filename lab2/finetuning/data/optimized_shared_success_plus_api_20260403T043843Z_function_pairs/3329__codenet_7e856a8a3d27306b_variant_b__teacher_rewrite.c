/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3329
 * Dataset record id: teacher::codenet_7e856a8a3d27306b_variant_b::grounded_direct_v1
 * sample_id: codenet_7e856a8a3d27306b_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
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
int count_block_sums_equal(const int *matrix, int rows, int cols, int block_h, int block_w, long long target) {
    if (!matrix || rows <= 0 || cols <= 0 || block_h <= 0 || block_w <= 0 ||
        block_h > rows || block_w > cols) {
        return 0;
    }

    int ans = 0;
    for (int r = 0; r + block_h <= rows; ++r) {
        for (int c = 0; c + block_w <= cols; ++c) {
            long long sum = 0;
            for (int i = 0; i < block_h; ++i) {
                const int *row_ptr = matrix + (r + i) * cols + c;
                for (int j = 0; j < block_w; ++j) {
                    sum += row_ptr[j];
                }
            }
            if (sum == target) {
                ++ans;
            }
        }
    }
    return ans;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_block_sums_equal(const int *matrix, int rows, int cols, int block_h, int block_w, long long target)
{
    if (!matrix || rows <= 0 || cols <= 0 || block_h <= 0 || block_w <= 0 ||
        block_h > rows || block_w > cols) {
        return 0;
    }

    int ans = 0;
    size_t vlmax = __riscv_vsetvl_e32m1((size_t)block_w);
    vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);
    vint64m2_t vzero64 = __riscv_vmv_v_x_i64m2(0, vlmax);
    vint64m1_t vzero64m1 = __riscv_vmv_v_x_i64m1(0, 1);

    for (int r = 0; r + block_h <= rows; ++r) {
        for (int c = 0; c + block_w <= cols; ++c) {
            vint64m2_t vacc = vzero64;
            for (int i = 0; i < block_h; ++i) {
                const int *row_ptr = matrix + (r + i) * cols + c;
                for (int j = 0; j < block_w;) {
                    int remain = block_w - j;
                    int blk = (remain < (int)vlmax) ? remain : (int)vlmax;
                    vbool32_t active = __riscv_vmsltu_vx_u32m1_b32(vid, (unsigned int)blk, vlmax);
                    vint32m1_t v = __riscv_vle32_v_i32m1_m(active, row_ptr + j, vlmax);
                    vacc = __riscv_vadd_vv_i64m2_m(active, vacc, __riscv_vwadd_vx_i64m2(v, 0, vlmax), vlmax);
                    j += blk;
                }
            }
            long long sum =
                __riscv_vmv_x_s_i64m1_i64(__riscv_vredsum_vs_i64m2_i64m1(vacc, vzero64m1, vlmax));
            if (sum == target) {
                ++ans;
            }
        }
    }

    return ans;
}
