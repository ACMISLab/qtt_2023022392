/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7009
 * Dataset record id: teacher::codenet_a862c7000628f897_variant_b::grounded_direct_v1
 * sample_id: codenet_a862c7000628f897_variant_b
 * split: val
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
int count_monotonic_split_blocks(const int *matrix, int rows, int cols, int block_h, int block_w) {
    if (matrix == 0 || rows <= 0 || cols <= 0 || block_h <= 0 || block_w < 2) {
        return 0;
    }

    int count = 0;
    int mid = block_w / 2;

    for (int top = 0; top + block_h <= rows; top += block_h) {
        for (int left = 0; left + block_w <= cols; left += block_w) {
            int ok = 1;
            long long left_sum = 0;
            long long right_sum = 0;

            for (int i = 0; i < block_h && ok; ++i) {
                int row_base = (top + i) * cols + left;

                for (int j = 0; j < mid - 1; ++j) {
                    if (matrix[row_base + j] > matrix[row_base + j + 1]) {
                        ok = 0;
                        break;
                    }
                }

                for (int j = mid; j < block_w - 1 && ok; ++j) {
                    if (matrix[row_base + j] > matrix[row_base + j + 1]) {
                        ok = 0;
                        break;
                    }
                }

                for (int j = 0; j < mid; ++j) {
                    left_sum += matrix[row_base + j];
                }
                for (int j = mid; j < block_w; ++j) {
                    right_sum += matrix[row_base + j];
                }
            }

            if (ok && left_sum <= right_sum) {
                ++count;
            }
        }
    }

    return count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_monotonic_split_blocks(const int *matrix, int rows, int cols, int block_h, int block_w) {
    if (matrix == 0 || rows <= 0 || cols <= 0 || block_h <= 0 || block_w < 2) {
        return 0;
    }

    int count = 0;
    int mid = block_w / 2;
    size_t one_vl32 = __riscv_vsetvl_e32m1(1);
    size_t one_vl64 = __riscv_vsetvl_e64m1(1);

    for (int top = 0; top + block_h <= rows; top += block_h) {
        for (int left = 0; left + block_w <= cols; left += block_w) {
            int ok = 1;
            long long left_sum = 0;
            long long right_sum = 0;

            for (int i = 0; i < block_h && ok; ++i) {
                int row_base = (top + i) * cols + left;

                {
                    int j = 0;
                    int has_prev = 0;
                    int prev = 0;
                    size_t vlmax = __riscv_vsetvl_e32m1((size_t)mid);
                    vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vlmax);

                    while (j < mid && ok) {
                        size_t vl = __riscv_vsetvl_e32m1((size_t)(mid - j));
                        const int32_t *base = (const int32_t *)(matrix + row_base + j);
                        vint32m1_t v = __riscv_vle32_v_i32m1(base, vl);

                        int first = __riscv_vmv_x_s_i32m1_i32(v);
                        int ins = has_prev ? prev : first;
                        vint32m1_t vprev = __riscv_vslide1up_vx_i32m1(v, ins, vl);
                        vbool32_t bad = __riscv_vmsgt_vv_i32m1_b32(vprev, v, vl);
                        if (__riscv_vfirst_m_b32(bad, vl) >= 0) {
                            ok = 0;
                            break;
                        }

                        vint32m1_t vlast = __riscv_vslidedown_vx_i32m1(v, vl - 1, 1);
                        prev = __riscv_vmv_x_s_i32m1_i32(vlast);
                        has_prev = 1;

                        vint64m2_t v64 = __riscv_vsext_vf2_i64m2(v, vl);
                        vacc = __riscv_vadd_vv_i64m2(vacc, v64, vl);
                        j += (int)vl;
                    }

                    if (ok) {
                        vint64m1_t z = __riscv_vmv_v_x_i64m1(0, vlmax);
                        vint64m1_t r = __riscv_vredsum_vs_i64m2_i64m1(vacc, z, vlmax);
                        long tmp[1];
                        __riscv_vse64_v_i64m1(tmp, r, one_vl64);
                        left_sum += (long long)tmp[0];
                    }
                }

                if (!ok) {
                    break;
                }

                {
                    int j = mid;
                    int has_prev = 0;
                    int prev = 0;
                    int right_len = block_w - mid;
                    size_t vlmax = __riscv_vsetvl_e32m1((size_t)right_len);
                    vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vlmax);

                    while (j < block_w && ok) {
                        size_t vl = __riscv_vsetvl_e32m1((size_t)(block_w - j));
                        const int32_t *base = (const int32_t *)(matrix + row_base + j);
                        vint32m1_t v = __riscv_vle32_v_i32m1(base, vl);

                        int first = __riscv_vmv_x_s_i32m1_i32(v);
                        int ins = has_prev ? prev : first;
                        vint32m1_t vprev = __riscv_vslide1up_vx_i32m1(v, ins, vl);
                        vbool32_t bad = __riscv_vmsgt_vv_i32m1_b32(vprev, v, vl);
                        if (__riscv_vfirst_m_b32(bad, vl) >= 0) {
                            ok = 0;
                            break;
                        }

                        vint32m1_t vlast = __riscv_vslidedown_vx_i32m1(v, vl - 1, 1);
                        prev = __riscv_vmv_x_s_i32m1_i32(vlast);
                        has_prev = 1;

                        vint64m2_t v64 = __riscv_vsext_vf2_i64m2(v, vl);
                        vacc = __riscv_vadd_vv_i64m2(vacc, v64, vl);
                        j += (int)vl;
                    }

                    if (ok) {
                        vint64m1_t z = __riscv_vmv_v_x_i64m1(0, vlmax);
                        vint64m1_t r = __riscv_vredsum_vs_i64m2_i64m1(vacc, z, vlmax);
                        long tmp[1];
                        __riscv_vse64_v_i64m1(tmp, r, one_vl64);
                        right_sum += (long long)tmp[0];
                    }
                }
            }

            if (ok && left_sum <= right_sum) {
                ++count;
            }
        }
    }

    return count;
}
