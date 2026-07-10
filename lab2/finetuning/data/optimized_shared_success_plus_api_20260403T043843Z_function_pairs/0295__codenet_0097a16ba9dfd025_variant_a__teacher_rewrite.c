/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0295
 * Dataset record id: teacher::codenet_0097a16ba9dfd025_variant_a::grounded_direct_v1
 * sample_id: codenet_0097a16ba9dfd025_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: cpp_corpus_thealgorithms_fission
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
int block_stride_reduce(const int *mat, int rows, int cols, int i, int j, int block, int stride, int threshold, int *lane_score) {
    if (rows <= 0 || cols <= 0 || block <= 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }
    if (i < 0) {
        i = 0;
    } else if (i >= rows) {
        i = rows - 1;
    }
    if (j < 0) {
        j = 0;
    } else if (j >= cols) {
        j = cols - 1;
    }

    int sx = (i / block) * block;
    int sy = (j / block) * block;
    int sum = 0;
    int hits = 0;

    for (int x = sx; x < sx + block && x < rows; ++x) {
        int lane_offset = (x - sx) % stride;
        for (int y = sy + lane_offset; y < sy + block && y < cols; y += stride) {
            int idx = x * cols + y;
            int lane = y - sy;
            int v = mat[idx];

            sum += v;
            if (v >= threshold) {
                hits += 1;
                lane_score[lane] += 1;
            } else {
                lane_score[lane] -= 1;
            }
        }
    }

    if (hits == 0) {
        return 0;
    }
    return sum / hits;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int block_stride_reduce(const int *mat, int rows, int cols, int i, int j, int block, int stride, int threshold, int *lane_score)
{
    if (rows <= 0 || cols <= 0 || block <= 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }
    if (i < 0) {
        i = 0;
    } else if (i >= rows) {
        i = rows - 1;
    }
    if (j < 0) {
        j = 0;
    } else if (j >= cols) {
        j = cols - 1;
    }

    int sx = (i / block) * block;
    int sy = (j / block) * block;
    int sum = 0;
    int hits = 0;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    for (int x = sx; x < sx + block && x < rows; ++x) {
        int lane_offset = (x - sx) % stride;
        int start_y = sy + lane_offset;
        int limit = sy + block;
        if (limit > cols) {
            limit = cols;
        }
        if (start_y >= limit) {
            continue;
        }

        int count = 1 + (limit - 1 - start_y) / stride;
        const int *src = mat + x * cols + start_y;
        int *dst = lane_score + (start_y - sy);

        for (int k = 0; k < count; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(count - k));
            vint32m1_t vals = __riscv_vlse32_v_i32m1(src + k * stride, byte_stride, vl);
            vint32m1_t scores = __riscv_vlse32_v_i32m1(dst + k * stride, byte_stride, vl);

            vbool32_t ge = __riscv_vmsge_vx_i32m1_b32(vals, threshold, vl);
            hits += (int)__riscv_vcpop_m_b32(ge, vl);

            vint32m1_t vacc0 = __riscv_vmv_v_x_i32m1(0, vl);
            vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vals, vacc0, vl);
            int partial = 0;
            __riscv_vse32_v_i32m1(&partial, vred, 1);
            sum += partial;

            vint32m1_t scores_inc = __riscv_vadd_vx_i32m1(scores, 1, vl);
            vint32m1_t scores_dec = __riscv_vadd_vx_i32m1(scores, -1, vl);
            vint32m1_t out = __riscv_vmerge_vvm_i32m1(scores_dec, scores_inc, ge, vl);
            __riscv_vsse32_v_i32m1(dst + k * stride, byte_stride, out, vl);
            k += (int)vl;
        }
    }

    if (hits == 0) {
        return 0;
    }
    return sum / hits;
}
