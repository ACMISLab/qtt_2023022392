/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5183
 * Dataset record id: teacher::codenet_cd3f95dd54b34461_variant_b::grounded_direct_v1
 * sample_id: codenet_cd3f95dd54b34461_variant_b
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
void encode_octal_neighborhood(const int *src, int rows, int cols, int src_stride, unsigned int *dst, int dst_stride)
{
    int r = 0;
    while (r < rows) {
        int c = 0;
        while (c < cols) {
            dst[r * dst_stride + c] = 0u;
            c++;
        }
        r++;
    }

    r = 1;
    while (r + 1 < rows) {
        int c = 1;
        while (c + 1 < cols) {
            int center = src[r * src_stride + c];
            unsigned int code = 0u;
            unsigned int weight = 1u;

            int nr = r - 1;
            while (nr <= r + 1) {
                int nc = c - 1;
                while (nc <= c + 1) {
                    if (nr != r || nc != c) {
                        int neighbor = src[nr * src_stride + nc];
                        code += (neighbor >= center ? 1u : 0u) * weight;
                        weight *= 8u;
                    }
                    nc++;
                }
                nr++;
            }

            dst[r * dst_stride + c] = code;
            c++;
        }
        r++;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void encode_octal_neighborhood(const int *src, int rows, int cols, int src_stride, unsigned int *dst, int dst_stride)
{
    const int32_t weights[8] = {1, 8, 64, 512, 4096, 32768, 262144, 2097152};

    int r = 0;
    while (r < rows) {
        int c = 0;
        int32_t *drow = (int32_t *)(dst + r * dst_stride);
        while (c < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1(drow + c, vzero, vl);
            c += (int)vl;
        }
        r++;
    }

    r = 1;
    while (r + 1 < rows) {
        const int32_t *row_prev = (const int32_t *)(src + (r - 1) * src_stride);
        const int32_t *row_curr = (const int32_t *)(src + r * src_stride);
        const int32_t *row_next = (const int32_t *)(src + (r + 1) * src_stride);
        unsigned int *dst_row = dst + r * dst_stride;

        int c = 1;
        while (c + 1 < cols) {
            const size_t vl = __riscv_vsetvl_e32m1((size_t)((cols - 1) - c));
            const vint32m1_t vcenter = __riscv_vle32_v_i32m1(row_curr + c, vl);

            vint32m1_t vcode = __riscv_vmv_v_x_i32m1(0, vl);

            vint32m1_t vneighbor = __riscv_vle32_v_i32m1(row_prev + (c - 1), vl);
            vcode = __riscv_vadd_vx_i32m1_m(__riscv_vmsge_vv_i32m1_b32(vneighbor, vcenter, vl), vcode, weights[0], vl);
            vneighbor = __riscv_vle32_v_i32m1(row_prev + c, vl);
            vcode = __riscv_vadd_vx_i32m1_m(__riscv_vmsge_vv_i32m1_b32(vneighbor, vcenter, vl), vcode, weights[1], vl);
            vneighbor = __riscv_vle32_v_i32m1(row_prev + (c + 1), vl);
            vcode = __riscv_vadd_vx_i32m1_m(__riscv_vmsge_vv_i32m1_b32(vneighbor, vcenter, vl), vcode, weights[2], vl);
            vneighbor = __riscv_vle32_v_i32m1(row_curr + (c - 1), vl);
            vcode = __riscv_vadd_vx_i32m1_m(__riscv_vmsge_vv_i32m1_b32(vneighbor, vcenter, vl), vcode, weights[3], vl);
            vneighbor = __riscv_vle32_v_i32m1(row_curr + (c + 1), vl);
            vcode = __riscv_vadd_vx_i32m1_m(__riscv_vmsge_vv_i32m1_b32(vneighbor, vcenter, vl), vcode, weights[4], vl);
            vneighbor = __riscv_vle32_v_i32m1(row_next + (c - 1), vl);
            vcode = __riscv_vadd_vx_i32m1_m(__riscv_vmsge_vv_i32m1_b32(vneighbor, vcenter, vl), vcode, weights[5], vl);
            vneighbor = __riscv_vle32_v_i32m1(row_next + c, vl);
            vcode = __riscv_vadd_vx_i32m1_m(__riscv_vmsge_vv_i32m1_b32(vneighbor, vcenter, vl), vcode, weights[6], vl);
            vneighbor = __riscv_vle32_v_i32m1(row_next + (c + 1), vl);
            vcode = __riscv_vadd_vx_i32m1_m(__riscv_vmsge_vv_i32m1_b32(vneighbor, vcenter, vl), vcode, weights[7], vl);

            __riscv_vse32_v_i32m1((int32_t *)(dst_row + c), vcode, vl);
            c += (int)vl;
        }

        r++;
    }
}
