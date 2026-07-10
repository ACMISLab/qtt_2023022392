/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6617
 * Dataset record id: teacher::codenet_02c378e92bcf23bd_variant_b::grounded_direct_v1
 * sample_id: codenet_02c378e92bcf23bd_variant_b
 * split: val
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
void run_length_neighbor_blend(const int *src, int rows, int cols, int stride, int *dst, int dst_stride) {
    if (!src || !dst || rows <= 0 || cols <= 0 || stride < cols || dst_stride < cols) {
        return;
    }

    int r = 0;
    while (r < rows) {
        int c = 0;
        while (c < cols) {
            int current = src[r * stride + c];
            int run = 1;

            while (c + run < cols && src[r * stride + c + run] == current) {
                run++;
            }

            int acc = 0;
            int count = 0;
            int rr = r - 1;
            while (rr <= r + 1) {
                if (rr >= 0 && rr < rows) {
                    int k = 0;
                    while (k < run) {
                        int cc = c + k;
                        if (cc < cols) {
                            acc += src[rr * stride + cc];
                            count++;
                        }
                        k++;
                    }
                }
                rr++;
            }

            int blended = (count > 0) ? (acc / count) : current;
            int k = 0;
            while (k < run) {
                dst[r * dst_stride + c + k] = blended;
                k++;
            }

            c += run;
        }
        r++;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void run_length_neighbor_blend(const int *src, int rows, int cols, int stride, int *dst, int dst_stride)
{
    if (!src || !dst || rows <= 0 || cols <= 0 || stride < cols || dst_stride < cols) {
        return;
    }

    for (int r = 0; r < rows; ++r) {
        const int *src_row = src + (ptrdiff_t)r * (ptrdiff_t)stride;
        int *dst_row = dst + (ptrdiff_t)r * (ptrdiff_t)dst_stride;

        int c = 0;
        while (c < cols) {
            int current = src_row[c];
            int end = c + 1;

            while (end < cols) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - end));
                vint32m1_t v = __riscv_vle32_v_i32m1(src_row + end, vl);
                vbool32_t mismatch = __riscv_vmsne_vx_i32m1_b32(v, current, vl);
                long first = __riscv_vfirst_m_b32(mismatch, vl);
                if (first < 0) {
                    end += (int)vl;
                } else {
                    end += (int)first;
                    break;
                }
            }

            int run = end - c;
            if (run <= 0) {
                run = 1;
            }

            int acc = 0;
            int valid_rows = 0;
            for (int rr = r - 1; rr <= r + 1; ++rr) {
                if (rr < 0 || rr >= rows) {
                    continue;
                }

                const int *nrow = src + (ptrdiff_t)rr * (ptrdiff_t)stride + c;
                size_t vlmax = __riscv_vsetvl_e32m1((size_t)run);
                vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);
                vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
                vint32m1_t vacc = vzero;

                for (int k = 0; k < run; k += (int)vlmax) {
                    size_t remaining = (size_t)(run - k);
                    vbool32_t active = __riscv_vmsltu_vx_u32m1_b32(vid, remaining, vlmax);
                    vint32m1_t vx = __riscv_vle32_v_i32m1_m(active, nrow + k, vlmax);
                    vint32m1_t vaddend = __riscv_vmerge_vvm_i32m1(vzero, vx, active, vlmax);
                    vacc = __riscv_vadd_vv_i32m1(vacc, vaddend, vlmax);
                }

                vint32m1_t vres = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
                acc += __riscv_vmv_x_s_i32m1_i32(vres);
                ++valid_rows;
            }

            int count = valid_rows * run;
            int blended = (count > 0) ? (acc / count) : current;

            for (int k = 0; k < run; ) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(run - k));
                vint32m1_t vblend = __riscv_vmv_v_x_i32m1(blended, vl);
                __riscv_vse32_v_i32m1(dst_row + c + k, vblend, vl);
                k += (int)vl;
            }

            c += run;
        }
    }
}
