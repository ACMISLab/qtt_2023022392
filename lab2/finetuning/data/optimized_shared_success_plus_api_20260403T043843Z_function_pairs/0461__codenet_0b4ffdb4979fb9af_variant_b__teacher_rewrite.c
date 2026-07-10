/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0461
 * Dataset record id: teacher::codenet_0b4ffdb4979fb9af_variant_b::grounded_direct_v1
 * sample_id: codenet_0b4ffdb4979fb9af_variant_b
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
int blockwise_accumulate_and_align(const int *src, int *dst, int rows, int cols, int block_h, int block_w, int align_base) {
    if (!src || !dst || rows <= 0 || cols <= 0 || block_h <= 0 || block_w <= 0) {
        return 0;
    }

    int processed = 0;
    int br = 0;
    while (br < rows) {
        int bc = 0;
        while (bc < cols) {
            int r_end = br + block_h;
            int c_end = bc + block_w;
            if (r_end > rows) r_end = rows;
            if (c_end > cols) c_end = cols;

            int sum = 0;
            int count = 0;
            int r = br;
            while (r < r_end) {
                int c = bc;
                while (c < c_end) {
                    sum += src[r * cols + c];
                    count++;
                    c++;
                }
                r++;
            }

            int base = align_base;
            if (base <= 0) {
                base = count > 0 ? count : 1;
            }
            int avg = count > 0 ? (sum / count) : 0;

            r = br;
            while (r < r_end) {
                int c = bc;
                while (c < c_end) {
                    int idx = r * cols + c;
                    int v = src[idx] + avg;
                    int rem = v % base;
                    while (rem != 0) {
                        v++;
                        rem = v % base;
                    }
                    dst[idx] = v;
                    processed++;
                    c++;
                }
                r++;
            }

            bc += block_w;
        }
        br += block_h;
    }

    return processed;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int blockwise_accumulate_and_align(const int *src, int *dst, int rows, int cols, int block_h, int block_w, int align_base)
{
    if (!src || !dst || rows <= 0 || cols <= 0 || block_h <= 0 || block_w <= 0) {
        return 0;
    }

    int processed = 0;
    int br = 0;
    while (br < rows) {
        int bc = 0;
        while (bc < cols) {
            int r_end = br + block_h;
            int c_end = bc + block_w;
            if (r_end > rows) r_end = rows;
            if (c_end > cols) c_end = cols;

            int sum = 0;
            int count = 0;
            int width = c_end - bc;

            int r = br;
            while (r < r_end) {
                const int *row_ptr = src + r * cols + bc;
                int c = 0;
                while (c < width) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(width - c));
                    vint32m1_t v = __riscv_vle32_v_i32m1(row_ptr + c, vl);
                    vint32m1_t acc = __riscv_vmv_v_x_i32m1(0, vl);
                    vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(v, acc, vl);
                    int partial = 0;
                    __riscv_vse32_v_i32m1(&partial, red, 1);
                    sum += partial;
                    c += (int)vl;
                }
                count += width;
                r++;
            }

            int base = align_base;
            if (base <= 0) {
                base = count > 0 ? count : 1;
            }
            int avg = count > 0 ? (sum / count) : 0;

            r = br;
            while (r < r_end) {
                const int *src_row = src + r * cols + bc;
                int *dst_row = dst + r * cols + bc;
                int c = 0;
                while (c < width) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(width - c));
                    vint32m1_t v = __riscv_vle32_v_i32m1(src_row + c, vl);
                    v = __riscv_vadd_vx_i32m1(v, avg, vl);

                    vint32m1_t vrem = __riscv_vrem_vx_i32m1(v, base, vl);
                    vbool32_t vpos = __riscv_vmsgt_vx_i32m1_b32(vrem, 0, vl);
                    vint32m1_t vadj_neg = __riscv_vneg_v_i32m1(vrem, vl);
                    vint32m1_t vadj_pos = __riscv_vrsub_vx_i32m1(vrem, base, vl);
                    vint32m1_t vadj = __riscv_vmerge_vvm_i32m1(vadj_neg, vadj_pos, vpos, vl);
                    v = __riscv_vadd_vv_i32m1(v, vadj, vl);

                    __riscv_vse32_v_i32m1(dst_row + c, v, vl);
                    c += (int)vl;
                }
                r++;
            }

            processed += count;
            bc += block_w;
        }
        br += block_h;
    }

    return processed;
}
