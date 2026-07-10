/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5069
 * Dataset record id: teacher::codenet_c6efe1340ee1d800_variant_b::grounded_direct_v1
 * sample_id: codenet_c6efe1340ee1d800_variant_b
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
void neighborhood_bitcount_accumulate(const unsigned int *src, int rows, int cols, unsigned int *dst) {
    if (!src || !dst || rows <= 0 || cols <= 0) {
        return;
    }

    int r = 0;
    while (r < rows) {
        int c = 0;
        while (c < cols) {
            unsigned int total = 0;
            int rr = r - 1;

            while (rr <= r + 1) {
                if (rr >= 0 && rr < rows) {
                    int cc = c - 1;
                    while (cc <= c + 1) {
                        if (cc >= 0 && cc < cols) {
                            unsigned int v = src[rr * cols + cc];
                            while (v != 0U) {
                                total += (v & 1U);
                                v >>= 1;
                            }
                        }
                        cc++;
                    }
                }
                rr++;
            }

            dst[r * cols + c] = total;
            c++;
        }
        r++;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void neighborhood_bitcount_accumulate(const unsigned int *src, int rows, int cols, unsigned int *dst)
{
    if (!src || !dst || rows <= 0 || cols <= 0) {
        return;
    }

    size_t total_elems = (size_t)rows * (size_t)cols;
    {
        uintptr_t s_begin = (uintptr_t)(const void *)src;
        uintptr_t s_end = (uintptr_t)(const void *)(src + total_elems);
        uintptr_t d_begin = (uintptr_t)(const void *)dst;
        uintptr_t d_end = (uintptr_t)(const void *)(dst + total_elems);
        if (!(s_end <= d_begin || d_end <= s_begin)) {
            for (int r = 0; r < rows; ++r) {
                for (int c = 0; c < cols; ++c) {
                    unsigned int total = 0U;
                    for (int rr = r - 1; rr <= r + 1; ++rr) {
                        if (rr >= 0 && rr < rows) {
                            for (int cc = c - 1; cc <= c + 1; ++cc) {
                                if (cc >= 0 && cc < cols) {
                                    total += (unsigned int)__builtin_popcount(src[rr * cols + cc]);
                                }
                            }
                        }
                    }
                    dst[r * cols + c] = total;
                }
            }
            return;
        }
    }

    const uint32_t *psrc = (const uint32_t *)(const void *)src;
    uint32_t *pdst = (uint32_t *)(void *)dst;

    size_t vlmax32 = __riscv_vsetvlmax_e32m1();
    vuint32m1_t m1 = __riscv_vmv_v_x_u32m1(0x55555555u, vlmax32);
    vuint32m1_t m2 = __riscv_vmv_v_x_u32m1(0x33333333u, vlmax32);
    vuint32m1_t m4 = __riscv_vmv_v_x_u32m1(0x0F0F0F0Fu, vlmax32);

    size_t pos = 0;
    while (pos < total_elems) {
        size_t vl = __riscv_vsetvl_e32m1(total_elems - pos);
        vuint32m1_t v = __riscv_vle32_v_u32m1(psrc + pos, vl);

        vuint32m1_t x = v;
        vuint32m1_t t = __riscv_vsrl_vx_u32m1(x, 1, vl);
        t = __riscv_vand_vv_u32m1(t, m1, vl);
        x = __riscv_vsub_vv_u32m1(x, t, vl);

        vuint32m1_t a = __riscv_vand_vv_u32m1(x, m2, vl);
        vuint32m1_t b = __riscv_vsrl_vx_u32m1(x, 2, vl);
        b = __riscv_vand_vv_u32m1(b, m2, vl);
        x = __riscv_vadd_vv_u32m1(a, b, vl);

        t = __riscv_vsrl_vx_u32m1(x, 4, vl);
        x = __riscv_vadd_vv_u32m1(x, t, vl);
        x = __riscv_vand_vv_u32m1(x, m4, vl);

        t = __riscv_vsrl_vx_u32m1(x, 8, vl);
        x = __riscv_vadd_vv_u32m1(x, t, vl);
        t = __riscv_vsrl_vx_u32m1(x, 16, vl);
        x = __riscv_vadd_vv_u32m1(x, t, vl);

        vuint32m1_t bits = __riscv_vand_vx_u32m1(x, 0x3Fu, vl);
        __riscv_vse32_v_u32m1(pdst + pos, bits, vl);
        pos += vl;
    }

    int32_t row_buf_a[cols];
    int32_t row_buf_b[cols];
    int32_t *prev_out = row_buf_a;
    int32_t *curr_out = row_buf_b;
    int have_prev = 0;

    for (int r = 0; r < rows; ++r) {
        if (r > 0 && r + 1 < rows && cols > 2) {
            const int32_t *up = (const int32_t *)&dst[(r - 1) * cols];
            const int32_t *mid = (const int32_t *)&dst[r * cols];
            const int32_t *down = (const int32_t *)&dst[(r + 1) * cols];

            unsigned int left = 0U;
            left += (unsigned int)up[0];
            left += (unsigned int)up[1];
            left += (unsigned int)mid[0];
            left += (unsigned int)mid[1];
            left += (unsigned int)down[0];
            left += (unsigned int)down[1];
            curr_out[0] = (int32_t)left;

            int c = 1;
            while (c < cols - 1) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - 1 - c));

                vint32m1_t sum = __riscv_vmv_v_x_i32m1(0, vl);
                sum = __riscv_vadd_vv_i32m1(sum, __riscv_vle32_v_i32m1(up + c - 1, vl), vl);
                sum = __riscv_vadd_vv_i32m1(sum, __riscv_vle32_v_i32m1(up + c, vl), vl);
                sum = __riscv_vadd_vv_i32m1(sum, __riscv_vle32_v_i32m1(up + c + 1, vl), vl);
                sum = __riscv_vadd_vv_i32m1(sum, __riscv_vle32_v_i32m1(mid + c - 1, vl), vl);
                sum = __riscv_vadd_vv_i32m1(sum, __riscv_vle32_v_i32m1(mid + c, vl), vl);
                sum = __riscv_vadd_vv_i32m1(sum, __riscv_vle32_v_i32m1(mid + c + 1, vl), vl);
                sum = __riscv_vadd_vv_i32m1(sum, __riscv_vle32_v_i32m1(down + c - 1, vl), vl);
                sum = __riscv_vadd_vv_i32m1(sum, __riscv_vle32_v_i32m1(down + c, vl), vl);
                sum = __riscv_vadd_vv_i32m1(sum, __riscv_vle32_v_i32m1(down + c + 1, vl), vl);

                __riscv_vse32_v_i32m1(curr_out + c, sum, vl);
                c += (int)vl;
            }

            int last = cols - 1;
            unsigned int right = 0U;
            right += (unsigned int)up[last - 1];
            right += (unsigned int)up[last];
            right += (unsigned int)mid[last - 1];
            right += (unsigned int)mid[last];
            right += (unsigned int)down[last - 1];
            right += (unsigned int)down[last];
            curr_out[last] = (int32_t)right;
        } else {
            for (int c = 0; c < cols; ++c) {
                unsigned int total = 0U;
                for (int rr = r - 1; rr <= r + 1; ++rr) {
                    if (rr >= 0 && rr < rows) {
                        int cc_start = (c > 0) ? (c - 1) : c;
                        int cc_end = (c + 1 < cols) ? (c + 1) : c;
                        int base = rr * cols;
                        for (int cc = cc_start; cc <= cc_end; ++cc) {
                            total += dst[base + cc];
                        }
                    }
                }
                curr_out[c] = (int32_t)total;
            }
        }

        if (have_prev) {
            int out_base = (r - 1) * cols;
            int c = 0;
            while (c < cols) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
                vint32m1_t out_v = __riscv_vle32_v_i32m1(prev_out + c, vl);
                __riscv_vse32_v_i32m1((int32_t *)&dst[out_base + c], out_v, vl);
                c += (int)vl;
            }
        }

        int32_t *tmp = prev_out;
        prev_out = curr_out;
        curr_out = tmp;
        have_prev = 1;
    }

    if (have_prev) {
        int out_base = (rows - 1) * cols;
        int c = 0;
        while (c < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            vint32m1_t out_v = __riscv_vle32_v_i32m1(prev_out + c, vl);
            __riscv_vse32_v_i32m1((int32_t *)&dst[out_base + c], out_v, vl);
            c += (int)vl;
        }
    }
}
