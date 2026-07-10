/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1943
 * Dataset record id: teacher::codenet_45b36688882108db_variant_b::grounded_direct_v1
 * sample_id: codenet_45b36688882108db_variant_b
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
int smooth_grid_and_score(const int *src, int *dst, int rows, int cols)
{
    int r, c;
    int score = 0;

    if (!src || !dst || rows <= 0 || cols <= 0) {
        return 0;
    }

    for (r = 0; r < rows; ++r) {
        int base = r * cols;
        for (c = 0; c < cols; ++c) {
            int idx = base + c;
            int sum = src[idx];
            int count = 1;

            if (r > 0) {
                sum += src[idx - cols];
                count++;
            }
            if (r + 1 < rows) {
                sum += src[idx + cols];
                count++;
            }
            if (c > 0) {
                sum += src[idx - 1];
                count++;
            }
            if (c + 1 < cols) {
                sum += src[idx + 1];
                count++;
            }

            dst[idx] = sum / count;
            score += dst[idx] + r + c;
        }
    }

    return score;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int smooth_grid_and_score(const int *src, int *dst, int rows, int cols)
{
    if (!src || !dst || rows <= 0 || cols <= 0) {
        return 0;
    }

    int score = 0;

    if (rows < 3 || cols < 3) {
        for (int r = 0; r < rows; ++r) {
            const int base = r * cols;
            for (int c = 0; c < cols; ++c) {
                const int idx = base + c;
                int sum = src[idx];
                int count = 1;

                if (r > 0) {
                    sum += src[idx - cols];
                    count++;
                }
                if (r + 1 < rows) {
                    sum += src[idx + cols];
                    count++;
                }
                if (c > 0) {
                    sum += src[idx - 1];
                    count++;
                }
                if (c + 1 < cols) {
                    sum += src[idx + 1];
                    count++;
                }

                const int out = sum / count;
                dst[idx] = out;
                score += out + r + c;
            }
        }
        return score;
    }

    const size_t vlmax = __riscv_vsetvl_e32m1((size_t)(cols - 2));
    vint32m1_t vscore_acc = __riscv_vmv_v_x_i32m1(0, vlmax);

    {
        const int r = 0;
        const int base = 0;
        for (int c = 0; c < cols; ++c) {
            const int idx = base + c;
            int sum = src[idx];
            int count = 1;
            sum += src[idx + cols];
            count++;
            if (c > 0) {
                sum += src[idx - 1];
                count++;
            }
            if (c + 1 < cols) {
                sum += src[idx + 1];
                count++;
            }
            const int out = sum / count;
            dst[idx] = out;
            score += out + r + c;
        }
    }

    for (int r = 1; r + 1 < rows; ++r) {
        const int base = r * cols;

        {
            const int c = 0;
            const int idx = base + c;
            int sum = src[idx];
            int count = 1;
            sum += src[idx - cols];
            count++;
            sum += src[idx + cols];
            count++;
            sum += src[idx + 1];
            count++;
            const int out = sum / count;
            dst[idx] = out;
            score += out + r + c;
        }

        int c = 1;
        while (c < cols - 1) {
            const size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - 1 - c));

            const vint32m1_t v_center = __riscv_vle32_v_i32m1((const int32_t *)(src + base + c), vl);
            const vint32m1_t v_up = __riscv_vle32_v_i32m1((const int32_t *)(src + base - cols + c), vl);
            const vint32m1_t v_down = __riscv_vle32_v_i32m1((const int32_t *)(src + base + cols + c), vl);
            const vint32m1_t v_left = __riscv_vle32_v_i32m1((const int32_t *)(src + base + c - 1), vl);
            const vint32m1_t v_right = __riscv_vle32_v_i32m1((const int32_t *)(src + base + c + 1), vl);

            vint32m1_t v_sum = __riscv_vadd_vv_i32m1(v_center, v_up, vl);
            v_sum = __riscv_vadd_vv_i32m1(v_sum, v_down, vl);
            v_sum = __riscv_vadd_vv_i32m1(v_sum, v_left, vl);
            v_sum = __riscv_vadd_vv_i32m1(v_sum, v_right, vl);

            const vint32m1_t v_out = __riscv_vdiv_vx_i32m1(v_sum, 5, vl);
            __riscv_vse32_v_i32m1((int32_t *)(dst + base + c), v_out, vl);

            const vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
            const vuint32m1_t vc_u = __riscv_vadd_vx_u32m1(vid, (uint32_t)c, vl);
            const vint32m1_t vc = __riscv_vreinterpret_v_u32m1_i32m1(vc_u);

            vint32m1_t v_sc = __riscv_vadd_vx_i32m1(v_out, r, vl);
            v_sc = __riscv_vadd_vv_i32m1(v_sc, vc, vl);
            vscore_acc = __riscv_vadd_vv_i32m1(vscore_acc, v_sc, vl);

            c += (int)vl;
        }

        {
            const int c = cols - 1;
            const int idx = base + c;
            int sum = src[idx];
            int count = 1;
            sum += src[idx - cols];
            count++;
            sum += src[idx + cols];
            count++;
            sum += src[idx - 1];
            count++;
            const int out = sum / count;
            dst[idx] = out;
            score += out + r + c;
        }
    }

    {
        const int r = rows - 1;
        const int base = r * cols;
        for (int c = 0; c < cols; ++c) {
            const int idx = base + c;
            int sum = src[idx];
            int count = 1;
            sum += src[idx - cols];
            count++;
            if (c > 0) {
                sum += src[idx - 1];
                count++;
            }
            if (c + 1 < cols) {
                sum += src[idx + 1];
                count++;
            }
            const int out = sum / count;
            dst[idx] = out;
            score += out + r + c;
        }
    }

    const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    const vint32m1_t v_red = __riscv_vredsum_vs_i32m1_i32m1(vscore_acc, vzero, vlmax);
    score += __riscv_vmv_x_s_i32m1_i32(v_red);

    return score;
}
