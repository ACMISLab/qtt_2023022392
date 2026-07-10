/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2122
 * Dataset record id: teacher::codenet_4cc86d96ab1a42e9_variant_b::grounded_direct_v1
 * sample_id: codenet_4cc86d96ab1a42e9_variant_b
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
int collect_monotonic_block_sums(const int *matrix, int rows, int cols, int block_h, int block_w, long *sums, int max_sums) {
    if (!matrix || rows <= 0 || cols <= 0 || block_h <= 0 || block_w <= 0) {
        return 0;
    }
    if (block_h > rows || block_w > cols) {
        return 0;
    }
    if (max_sums < 0) {
        max_sums = 0;
    }
    if (!sums && max_sums > 0) {
        return 0;
    }

    int written = 0;
    for (int r0 = 0; r0 <= rows - block_h; ++r0) {
        for (int c0 = 0; c0 <= cols - block_w; ++c0) {
            int flag = 1;

            for (int r = 0; r < block_h; ++r) {
                int base = (r0 + r) * cols + c0;
                for (int k = 1; k < block_w; ++k) {
                    if (matrix[base + k - 1] > matrix[base + k]) {
                        flag = 0;
                        break;
                    }
                }
                if (!flag) {
                    break;
                }
            }

            if (flag) {
                long acc = 0;
                for (int r = 0; r < block_h; ++r) {
                    int base = (r0 + r) * cols + c0;
                    for (int c = 0; c < block_w; ++c) {
                        acc += matrix[base + c];
                    }
                }
                if (written < max_sums) {
                    sums[written] = acc;
                }
                ++written;
            }
        }
    }
    return written;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int collect_monotonic_block_sums(const int *matrix, int rows, int cols, int block_h, int block_w, long *sums, int max_sums)
{
    if (!matrix || rows <= 0 || cols <= 0 || block_h <= 0 || block_w <= 0) {
        return 0;
    }
    if (block_h > rows || block_w > cols) {
        return 0;
    }
    if (max_sums < 0) {
        max_sums = 0;
    }
    if (!sums && max_sums > 0) {
        return 0;
    }

    const size_t bw = (size_t)block_w;
    const size_t vlmax = __riscv_vsetvl_e32m1(bw);
    const vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);

    int written = 0;
    for (int r0 = 0; r0 <= rows - block_h; ++r0) {
        for (int c0 = 0; c0 <= cols - block_w; ++c0) {
            int flag = 1;

            for (int r = 0; r < block_h; ++r) {
                const int *row_ptr = matrix + (r0 + r) * cols + c0;
                for (int k = 0; k + 1 < block_w; ) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(block_w - 1 - k));
                    const vint32m1_t vprev =
                        __riscv_vle32_v_i32m1((const int32_t *)(row_ptr + k), vl);
                    const vint32m1_t vnext =
                        __riscv_vle32_v_i32m1((const int32_t *)(row_ptr + k + 1), vl);
                    const vbool32_t viol = __riscv_vmslt_vv_i32m1_b32(vnext, vprev, vl);
                    if (__riscv_vfirst_m_b32(viol, vl) >= 0) {
                        flag = 0;
                        break;
                    }
                    k += (int)vl;
                }
                if (!flag) break;
            }

            if (flag) {
                __riscv_vsetvl_e32m1(vlmax);
                vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vlmax);
                for (int r = 0; r < block_h; ++r) {
                    const int *row_ptr = matrix + (r0 + r) * cols + c0;
                    for (size_t c = 0; c < bw; c += vlmax) {
                        const size_t rem = bw - c;
                        const vbool32_t m =
                            __riscv_vmsltu_vx_u32m1_b32(vid, (uint32_t)rem, vlmax);
                        const vint32m1_t v =
                            __riscv_vle32_v_i32m1_m(m, (const int32_t *)(row_ptr + c), vlmax);
                        vacc = __riscv_vwmacc_vx_i64m2_m(m, vacc, 1, v, vlmax);
                    }
                }

                __riscv_vsetvl_e64m2(vlmax);
                vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, 1);
                vint64m1_t vsum = __riscv_vredsum_vs_i64m2_i64m1(vacc, vzero, vlmax);
                long acc = (long)__riscv_vmv_x_s_i64m1_i64(vsum);
                if (written < max_sums) {
                    sums[written] = acc;
                }
                ++written;
            }
        }
    }
    return written;
}
