/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1564
 * Dataset record id: teacher::codenet_37d5e240e41bc2e9_variant_b::grounded_direct_v1
 * sample_id: codenet_37d5e240e41bc2e9_variant_b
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
void compute_block_edge_quant_levels(const int *src, int rows, int cols, int stride,
                                     unsigned char *levels, int level_stride,
                                     int block_h, int block_w)
{
    if (src == 0 || levels == 0 || rows <= 0 || cols <= 0 ||
        stride < cols || level_stride < cols || block_h <= 0 || block_w <= 0) {
        return;
    }

    int br = 0;
    while (br < rows) {
        int bc = 0;
        while (bc < cols) {
            int r_end = br + block_h;
            int c_end = bc + block_w;
            if (r_end > rows) r_end = rows;
            if (c_end > cols) c_end = cols;

            unsigned long long activity = 0ull;
            int samples = 0;

            int r = br;
            while (r < r_end) {
                int c = bc;
                while (c < c_end) {
                    int idx = r * stride + c;
                    int v = src[idx];

                    if (c > bc) {
                        int d = v - src[idx - 1];
                        if (d < 0) d = -d;
                        activity += (unsigned long long)d;
                        samples++;
                    }
                    if (r > br) {
                        int d = v - src[idx - stride];
                        if (d < 0) d = -d;
                        activity += (unsigned long long)d;
                        samples++;
                    }
                    c++;
                }
                r++;
            }

            unsigned long long score = (samples > 0) ? (activity / (unsigned long long)samples) : 0ull;
            unsigned char q = 0;

            if (score != 0ull) {
                unsigned long long mask = 1ull;
                while ((mask << 1) != 0ull && (mask << 1) <= score) {
                    mask <<= 1;
                    q++;
                }
                q = (unsigned char)(q + 1u);
            }

            r = br;
            while (r < r_end) {
                int c = bc;
                while (c < c_end) {
                    levels[r * level_stride + c] = q;
                    c++;
                }
                r++;
            }

            bc += block_w;
        }
        br += block_h;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void compute_block_edge_quant_levels(const int *src, int rows, int cols, int stride, unsigned char *levels, int level_stride, int block_h, int block_w)
{
    if (src == 0 || levels == 0 || rows <= 0 || cols <= 0 ||
        stride < cols || level_stride < cols || block_h <= 0 || block_w <= 0) {
        return;
    }

    for (int br = 0; br < rows; br += block_h) {
        int r_end = br + block_h;
        if (r_end > rows) r_end = rows;

        for (int bc = 0; bc < cols; bc += block_w) {
            int c_end = bc + block_w;
            if (c_end > cols) c_end = cols;

            const int h = r_end - br;
            const int w = c_end - bc;

            int samples = 0;
            if (w > 1) samples += h * (w - 1);
            if (h > 1) samples += (h - 1) * w;

            unsigned long long activity = 0ull;
            if (samples > 0) {
                const size_t vlmax = __riscv_vsetvl_e32m1((size_t)w);
                vuint32m1_t vacc = __riscv_vmv_v_x_u32m1(0u, vlmax);

                for (int r = br; r < r_end; ++r) {
                    const int *row_ptr = src + r * stride + bc;

                    if (w > 1) {
                        int c = 1;
                        while (c < w) {
                            size_t vl = __riscv_vsetvl_e32m1((size_t)(w - c));
                            const vint32m1_t vcur =
                                __riscv_vle32_v_i32m1((const int32_t *)(row_ptr + c), vl);
                            const vint32m1_t vlef =
                                __riscv_vle32_v_i32m1((const int32_t *)(row_ptr + c - 1), vl);
                            const vint32m1_t vdiff = __riscv_vsub_vv_i32m1(vcur, vlef, vl);
                            const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
                            const vint32m1_t vabs = __riscv_vmax_vv_i32m1(
                                vdiff, __riscv_vsub_vv_i32m1(vzero, vdiff, vl), vl);
                            vacc = __riscv_vadd_vv_u32m1(
                                vacc, __riscv_vreinterpret_v_i32m1_u32m1(vabs), vl);
                            c += (int)vl;
                        }
                    }

                    if (r > br) {
                        const int *prev_row_ptr = row_ptr - stride;
                        int c = 0;
                        while (c < w) {
                            size_t vl = __riscv_vsetvl_e32m1((size_t)(w - c));
                            const vint32m1_t vcur =
                                __riscv_vle32_v_i32m1((const int32_t *)(row_ptr + c), vl);
                            const vint32m1_t vprv =
                                __riscv_vle32_v_i32m1((const int32_t *)(prev_row_ptr + c), vl);
                            const vint32m1_t vdiff = __riscv_vsub_vv_i32m1(vcur, vprv, vl);
                            const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
                            const vint32m1_t vabs = __riscv_vmax_vv_i32m1(
                                vdiff, __riscv_vsub_vv_i32m1(vzero, vdiff, vl), vl);
                            vacc = __riscv_vadd_vv_u32m1(
                                vacc, __riscv_vreinterpret_v_i32m1_u32m1(vabs), vl);
                            c += (int)vl;
                        }
                    }
                }

                const vuint32m1_t vact = __riscv_vredsum_vs_u32m1_u32m1(
                    vacc, __riscv_vmv_v_x_u32m1(0u, vlmax), vlmax);
                uint32_t act = 0;
                __riscv_vse32_v_u32m1(&act, vact, 1);
                activity = (unsigned long long)act;
            }

            const unsigned long long score =
                (samples > 0) ? (activity / (unsigned long long)samples) : 0ull;
            unsigned char q = 0;
            if (score != 0ull) {
                q = (unsigned char)(64u - (unsigned)__builtin_clzll(score));
            }

            for (int r = br; r < r_end; ++r) {
                unsigned char *row_out = levels + r * level_stride + bc;
                int c = 0;
                while (c < w) {
                    size_t vl = __riscv_vsetvl_e8m1((size_t)(w - c));
                    __riscv_vse8_v_u8m1(row_out + c, __riscv_vmv_v_x_u8m1(q, vl), vl);
                    c += (int)vl;
                }
            }
        }
    }
}
