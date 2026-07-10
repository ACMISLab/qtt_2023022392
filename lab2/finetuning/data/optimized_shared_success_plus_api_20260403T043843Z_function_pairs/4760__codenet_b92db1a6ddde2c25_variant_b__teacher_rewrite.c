/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4760
 * Dataset record id: teacher::codenet_b92db1a6ddde2c25_variant_b::grounded_direct_v1
 * sample_id: codenet_b92db1a6ddde2c25_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: c_corpus_thealgorithms_fission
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
long fuse_matrix_target_pairs(const int *a, int rows, int cols, int target)
{
    long result = 0;
    long first_count = 0;
    long second_weight = 0;

    for (int rb = 0; rb < rows; rb += 2) {
        int r_end = rb + 2;
        if (r_end > rows) {
            r_end = rows;
        }

        for (int cb = 0; cb < cols; cb += 4) {
            int c_end = cb + 4;
            if (c_end > cols) {
                c_end = cols;
            }

            for (int r = rb; r < r_end; ++r) {
                int row_base = r * cols;
                for (int c = cb; c < c_end; ++c) {
                    int idx = row_base + c;
                    int v = a[idx];

                    if (v == target) {
                        result += second_weight;
                        first_count += 1;
                        continue;
                    }

                    int neigh_sum = v;
                    if (r > 0) neigh_sum += a[idx - cols];
                    if (c > 0) neigh_sum += a[idx - 1];
                    if (r + 1 < rows) neigh_sum += a[idx + cols];
                    if (c + 1 < cols) neigh_sum += a[idx + 1];

                    second_weight += first_count * (long)(neigh_sum & 255);
                }
            }
        }
    }

    return result;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long fuse_matrix_target_pairs(const int *a, int rows, int cols, int target)
{
    long result = 0;
    long first_count = 0;
    long second_weight = 0;

    for (int rb = 0; rb < rows; rb += 2) {
        int r_end = rb + 2;
        if (r_end > rows) {
            r_end = rows;
        }

        for (int cb = 0; cb < cols; cb += 4) {
            int c_end = cb + 4;
            if (c_end > cols) {
                c_end = cols;
            }

            for (int r = rb; r < r_end; ++r) {
                int row_base = r * cols;
                int seg_len = c_end - cb;

                if (seg_len > 0 && cb > 0 && c_end < cols) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)seg_len);
                    const int *base_ptr = a + row_base + cb;

                    vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)base_ptr, vl);
                    vint32m1_t neigh = v;

                    if (r > 0) {
                        vint32m1_t top = __riscv_vle32_v_i32m1((const int32_t *)(base_ptr - cols), vl);
                        neigh = __riscv_vadd_vv_i32m1(neigh, top, vl);
                    }
                    if (r + 1 < rows) {
                        vint32m1_t bot = __riscv_vle32_v_i32m1((const int32_t *)(base_ptr + cols), vl);
                        neigh = __riscv_vadd_vv_i32m1(neigh, bot, vl);
                    }

                    vint32m1_t left = __riscv_vle32_v_i32m1((const int32_t *)(base_ptr - 1), vl);
                    vint32m1_t right = __riscv_vle32_v_i32m1((const int32_t *)(base_ptr + 1), vl);
                    neigh = __riscv_vadd_vv_i32m1(neigh, left, vl);
                    neigh = __riscv_vadd_vv_i32m1(neigh, right, vl);

                    vbool32_t mask_t = __riscv_vmseq_vx_i32m1_b32(v, target, vl);
                    vbool32_t mask_nt = __riscv_vmnot_m_b32(mask_t, vl);

                    vint64m2_t vzero64 = __riscv_vmv_v_x_i64m2(0, vl);

                    vint64m2_t tvec = vzero64;
                    tvec = __riscv_vadd_vx_i64m2_m(mask_t, tvec, 1, vl);

                    vint64m2_t ntvec = vzero64;
                    ntvec = __riscv_vadd_vx_i64m2_m(mask_nt, ntvec, 1, vl);

                    vint32m1_t w32 = __riscv_vand_vx_i32m1(neigh, 255, vl);
                    vint64m2_t w64 = __riscv_vsext_vf2_i64m2(w32, vl);
                    w64 = __riscv_vmul_vv_i64m2(w64, ntvec, vl);

                    vint64m2_t prefix_t = tvec;
                    for (size_t off = 1; off < vl; off <<= 1) {
                        vint64m2_t shifted = __riscv_vslideup_vx_i64m2(vzero64, prefix_t, off, vl);
                        prefix_t = __riscv_vadd_vv_i64m2(prefix_t, shifted, vl);
                    }
                    vint64m2_t excl_t = __riscv_vsub_vv_i64m2(prefix_t, tvec, vl);
                    vint64m2_t fc_before = __riscv_vadd_vx_i64m2(excl_t, (int64_t)first_count, vl);

                    vint64m2_t sw_inc = __riscv_vmul_vv_i64m2(w64, fc_before, vl);
                    vint64m2_t prefix_sw = sw_inc;
                    for (size_t off = 1; off < vl; off <<= 1) {
                        vint64m2_t shifted = __riscv_vslideup_vx_i64m2(vzero64, prefix_sw, off, vl);
                        prefix_sw = __riscv_vadd_vv_i64m2(prefix_sw, shifted, vl);
                    }
                    vint64m2_t excl_sw = __riscv_vsub_vv_i64m2(prefix_sw, sw_inc, vl);
                    vint64m2_t sw_before = __riscv_vadd_vx_i64m2(excl_sw, (int64_t)second_weight, vl);

                    vint64m2_t res_inc = __riscv_vmul_vv_i64m2(tvec, sw_before, vl);
                    vint64m2_t prefix_res = res_inc;
                    for (size_t off = 1; off < vl; off <<= 1) {
                        vint64m2_t shifted = __riscv_vslideup_vx_i64m2(vzero64, prefix_res, off, vl);
                        prefix_res = __riscv_vadd_vv_i64m2(prefix_res, shifted, vl);
                    }

                    vint64m2_t sum_t_v = __riscv_vslidedown_vx_i64m2(prefix_t, vl - 1, vl);
                    vint64m2_t sum_sw_v = __riscv_vslidedown_vx_i64m2(prefix_sw, vl - 1, vl);
                    vint64m2_t sum_res_v = __riscv_vslidedown_vx_i64m2(prefix_res, vl - 1, vl);

                    first_count += (long)__riscv_vmv_x_s_i64m2_i64(sum_t_v);
                    second_weight += (long)__riscv_vmv_x_s_i64m2_i64(sum_sw_v);
                    result += (long)__riscv_vmv_x_s_i64m2_i64(sum_res_v);
                } else {
                    for (int c = cb; c < c_end; ++c) {
                        int idx = row_base + c;
                        int v = a[idx];

                        if (v == target) {
                            result += second_weight;
                            first_count += 1;
                            continue;
                        }

                        int neigh_sum = v;
                        if (r > 0) neigh_sum += a[idx - cols];
                        if (c > 0) neigh_sum += a[idx - 1];
                        if (r + 1 < rows) neigh_sum += a[idx + cols];
                        if (c + 1 < cols) neigh_sum += a[idx + 1];

                        second_weight += first_count * (long)(neigh_sum & 255);
                    }
                }
            }
        }
    }

    return result;
}
