/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1933
 * Dataset record id: teacher::codenet_455badd7925ccd46_variant_b::grounded_direct_v1
 * sample_id: codenet_455badd7925ccd46_variant_b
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
long long accumulate_block_neighbor_energy(const int *mat, int rows, int cols, int stride, int delta)
{
    if (!mat || rows < 3 || cols < 3 || stride < cols || delta <= 0) {
        return 0;
    }

    long long total = 0;
    int block_id = 0;

    for (int br = 1; br < rows - 1; br += delta) {
        int r_end = br + delta;
        if (r_end > rows - 1) {
            r_end = rows - 1;
        }

        for (int bc = 1; bc < cols - 1; bc += delta) {
            int c_end = bc + delta;
            if (c_end > cols - 1) {
                c_end = cols - 1;
            }

            long long block_acc = 0;
            for (int r = br; r < r_end; ++r) {
                for (int c = bc; c < c_end; ++c) {
                    const int *center = mat + r * stride + c;
                    int neighborhood =
                        center[-stride - 1] + center[-stride] + center[-stride + 1] +
                        center[-1] + center[0] + center[1] +
                        center[stride - 1] + center[stride] + center[stride + 1];
                    block_acc += neighborhood;
                }
            }

            long long w = (long long)delta * block_id;
            total += block_acc * w * w;
            ++block_id;
        }
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long accumulate_block_neighbor_energy(const int *mat, int rows, int cols, int stride, int delta)
{
    if (!mat || rows < 3 || cols < 3 || stride < cols || delta <= 0) {
        return 0;
    }

    long long total = 0;
    int block_id = 0;

    for (int br = 1; br < rows - 1; br += delta) {
        int r_end = br + delta;
        if (r_end > rows - 1) {
            r_end = rows - 1;
        }

        for (int bc = 1; bc < cols - 1; bc += delta) {
            int c_end = bc + delta;
            if (c_end > cols - 1) {
                c_end = cols - 1;
            }

            int len = c_end - bc;
            const size_t vl = __riscv_vsetvl_e64m1((size_t)len);
            const int step = (int)vl;
            const int vec_len = (len / step) * step;

            vint64m1_t vacc = __riscv_vmv_v_x_i64m1(0, vl);
            long long block_tail = 0;

            for (int r = br; r < r_end; ++r) {
                int64_t top[len + 2];
                int64_t mid[len + 2];
                int64_t bot[len + 2];

                const int *row_top = mat + (r - 1) * stride + (bc - 1);
                const int *row_mid = mat + r * stride + (bc - 1);
                const int *row_bot = mat + (r + 1) * stride + (bc - 1);

                for (int j = 0; j < len + 2; ++j) {
                    top[j] = (int64_t)row_top[j];
                    mid[j] = (int64_t)row_mid[j];
                    bot[j] = (int64_t)row_bot[j];
                }

                for (int i = 0; i < vec_len; i += step) {
                    const vint64m1_t t0 = __riscv_vle64_v_i64m1(top + i, vl);
                    const vint64m1_t t1 = __riscv_vle64_v_i64m1(top + i + 1, vl);
                    const vint64m1_t t2 = __riscv_vle64_v_i64m1(top + i + 2, vl);

                    const vint64m1_t m0 = __riscv_vle64_v_i64m1(mid + i, vl);
                    const vint64m1_t m1 = __riscv_vle64_v_i64m1(mid + i + 1, vl);
                    const vint64m1_t m2 = __riscv_vle64_v_i64m1(mid + i + 2, vl);

                    const vint64m1_t b0 = __riscv_vle64_v_i64m1(bot + i, vl);
                    const vint64m1_t b1 = __riscv_vle64_v_i64m1(bot + i + 1, vl);
                    const vint64m1_t b2 = __riscv_vle64_v_i64m1(bot + i + 2, vl);

                    vint64m1_t sum = __riscv_vadd_vv_i64m1(t0, t1, vl);
                    sum = __riscv_vadd_vv_i64m1(sum, t2, vl);
                    sum = __riscv_vadd_vv_i64m1(sum, m0, vl);
                    sum = __riscv_vadd_vv_i64m1(sum, m1, vl);
                    sum = __riscv_vadd_vv_i64m1(sum, m2, vl);
                    sum = __riscv_vadd_vv_i64m1(sum, b0, vl);
                    sum = __riscv_vadd_vv_i64m1(sum, b1, vl);
                    sum = __riscv_vadd_vv_i64m1(sum, b2, vl);

                    vacc = __riscv_vadd_vv_i64m1(vacc, sum, vl);
                }

                for (int i = vec_len; i < len; ++i) {
                    block_tail += (long long)(top[i] + top[i + 1] + top[i + 2] +
                                              mid[i] + mid[i + 1] + mid[i + 2] +
                                              bot[i] + bot[i + 1] + bot[i + 2]);
                }
            }

            long long block_acc = block_tail;
            if (vec_len) {
                const size_t vl1 = __riscv_vsetvl_e64m1(1);
                const vint64m1_t vzero1 = __riscv_vmv_v_x_i64m1(0, vl1);
                const vint64m1_t red = __riscv_vredsum_vs_i64m1_i64m1(vacc, vzero1, vl);
                int64_t tmp = 0;
                __riscv_vse64_v_i64m1(&tmp, red, vl1);
                block_acc += (long long)tmp;
            }

            long long w = (long long)delta * block_id;
            total += block_acc * w * w;
            ++block_id;
        }
    }

    return total;
}
