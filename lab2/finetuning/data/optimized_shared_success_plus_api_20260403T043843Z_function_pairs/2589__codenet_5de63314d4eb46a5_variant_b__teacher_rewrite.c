/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2589
 * Dataset record id: teacher::codenet_5de63314d4eb46a5_variant_b::grounded_direct_v1
 * sample_id: codenet_5de63314d4eb46a5_variant_b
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
void binary_neighborhood_signature(const unsigned int *src, int rows, int cols, unsigned long *dst) {
    int r = 0;
    while (r < rows) {
        int c = 0;
        while (c < cols) {
            unsigned long total = 0UL;
            int rr = r - 1;
            while (rr <= r + 1) {
                if (rr >= 0 && rr < rows) {
                    const unsigned int *row_ptr = src + rr * cols;
                    int cc = c - 1;
                    while (cc <= c + 1) {
                        if (cc >= 0 && cc < cols) {
                            unsigned int value = row_ptr[cc];
                            unsigned long encoded = 0UL;
                            unsigned long place = 1UL;
                            while (value != 0U) {
                                encoded += (unsigned long)(value % 2U) * place;
                                value /= 2U;
                                place *= 10UL;
                            }
                            if (rr == r && cc == c) {
                                total += encoded * 2UL;
                            } else {
                                total += encoded;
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
void binary_neighborhood_signature(const unsigned int *src, int rows, int cols, unsigned long *dst) {
    if (rows <= 0 || cols <= 0) {
        return;
    }

    unsigned long buf0[cols];
    unsigned long buf1[cols];
    unsigned long buf2[cols];
    unsigned long *row_prev = buf0;
    unsigned long *row_curr = buf1;
    unsigned long *row_next = buf2;

    for (int c = 0; c < cols; ++c) {
        row_prev[c] = 0UL;
    }

    for (int c = 0; c < cols;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
        vuint32m1_t v = __riscv_vle32_v_u32m1((const uint32_t *)(src + c), vl);
        vuint64m2_t encoded = __riscv_vmv_v_x_u64m2(0ULL, vl);
        vuint32m1_t value = v;
        unsigned long place = 1UL;
        for (int k = 0; k < 32; ++k) {
            vuint32m1_t bit = __riscv_vand_vx_u32m1(value, 1U, vl);
            vbool32_t m = __riscv_vmsne_vx_u32m1_b32(bit, 0U, vl);
            encoded = __riscv_vadd_vx_u64m2_m(m, encoded, (uint64_t)place, vl);
            value = __riscv_vsrl_vx_u32m1(value, 1, vl);
            place *= 10UL;
        }
        __riscv_vse64_v_u64m2((uint64_t *)(row_curr + c), encoded, vl);
        c += (int)vl;
    }

    if (rows > 1) {
        const unsigned int *src_row_ptr = src + cols;
        for (int c = 0; c < cols;) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            vuint32m1_t v = __riscv_vle32_v_u32m1((const uint32_t *)(src_row_ptr + c), vl);
            vuint64m2_t encoded = __riscv_vmv_v_x_u64m2(0ULL, vl);
            vuint32m1_t value = v;
            unsigned long place = 1UL;
            for (int k = 0; k < 32; ++k) {
                vuint32m1_t bit = __riscv_vand_vx_u32m1(value, 1U, vl);
                vbool32_t m = __riscv_vmsne_vx_u32m1_b32(bit, 0U, vl);
                encoded = __riscv_vadd_vx_u64m2_m(m, encoded, (uint64_t)place, vl);
                value = __riscv_vsrl_vx_u32m1(value, 1, vl);
                place *= 10UL;
            }
            __riscv_vse64_v_u64m2((uint64_t *)(row_next + c), encoded, vl);
            c += (int)vl;
        }
    } else {
        for (int c = 0; c < cols; ++c) {
            row_next[c] = 0UL;
        }
    }

    for (int r = 0; r < rows; ++r) {
        unsigned long *dst_row_ptr = dst + (size_t)r * (size_t)cols;

        if (cols == 1) {
            unsigned long total = row_prev[0] + row_curr[0] + row_next[0] + row_curr[0];
            dst_row_ptr[0] = total;
        } else {
            {
                unsigned long total = row_prev[0] + row_prev[1] + row_curr[0] + row_curr[1] + row_next[0] +
                                      row_next[1] + row_curr[0];
                dst_row_ptr[0] = total;
            }
            if (cols > 2) {
                int c = 1;
                while (c < cols - 1) {
                    size_t vl = __riscv_vsetvl_e64m2((size_t)((cols - 1) - c));

                    vuint64m2_t p0 = __riscv_vle64_v_u64m2((const uint64_t *)(row_prev + c - 1), vl);
                    vuint64m2_t p1 = __riscv_vle64_v_u64m2((const uint64_t *)(row_prev + c), vl);
                    vuint64m2_t p2 = __riscv_vle64_v_u64m2((const uint64_t *)(row_prev + c + 1), vl);

                    vuint64m2_t s0 = __riscv_vadd_vv_u64m2(p0, p1, vl);
                    s0 = __riscv_vadd_vv_u64m2(s0, p2, vl);

                    vuint64m2_t c0 = __riscv_vle64_v_u64m2((const uint64_t *)(row_curr + c - 1), vl);
                    vuint64m2_t c1 = __riscv_vle64_v_u64m2((const uint64_t *)(row_curr + c), vl);
                    vuint64m2_t c2 = __riscv_vle64_v_u64m2((const uint64_t *)(row_curr + c + 1), vl);

                    vuint64m2_t s1 = __riscv_vadd_vv_u64m2(c0, c1, vl);
                    s1 = __riscv_vadd_vv_u64m2(s1, c2, vl);

                    vuint64m2_t n0 = __riscv_vle64_v_u64m2((const uint64_t *)(row_next + c - 1), vl);
                    vuint64m2_t n1 = __riscv_vle64_v_u64m2((const uint64_t *)(row_next + c), vl);
                    vuint64m2_t n2 = __riscv_vle64_v_u64m2((const uint64_t *)(row_next + c + 1), vl);

                    vuint64m2_t s2 = __riscv_vadd_vv_u64m2(n0, n1, vl);
                    s2 = __riscv_vadd_vv_u64m2(s2, n2, vl);

                    vuint64m2_t total = __riscv_vadd_vv_u64m2(s0, s1, vl);
                    total = __riscv_vadd_vv_u64m2(total, s2, vl);
                    total = __riscv_vadd_vv_u64m2(total, c1, vl);

                    __riscv_vse64_v_u64m2((uint64_t *)(dst_row_ptr + c), total, vl);
                    c += (int)vl;
                }
            }
            {
                unsigned long total = row_prev[cols - 2] + row_prev[cols - 1] + row_curr[cols - 2] +
                                      row_curr[cols - 1] + row_next[cols - 2] + row_next[cols - 1] +
                                      row_curr[cols - 1];
                dst_row_ptr[cols - 1] = total;
            }
        }

        if (r + 1 < rows) {
            unsigned long *tmp = row_prev;
            row_prev = row_curr;
            row_curr = row_next;
            row_next = tmp;

            int src_row = r + 2;
            if (src_row < rows) {
                const unsigned int *src_row_ptr = src + (size_t)src_row * (size_t)cols;
                for (int c = 0; c < cols;) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
                    vuint32m1_t v = __riscv_vle32_v_u32m1((const uint32_t *)(src_row_ptr + c), vl);
                    vuint64m2_t encoded = __riscv_vmv_v_x_u64m2(0ULL, vl);
                    vuint32m1_t value = v;
                    unsigned long place = 1UL;
                    for (int k = 0; k < 32; ++k) {
                        vuint32m1_t bit = __riscv_vand_vx_u32m1(value, 1U, vl);
                        vbool32_t m = __riscv_vmsne_vx_u32m1_b32(bit, 0U, vl);
                        encoded = __riscv_vadd_vx_u64m2_m(m, encoded, (uint64_t)place, vl);
                        value = __riscv_vsrl_vx_u32m1(value, 1, vl);
                        place *= 10UL;
                    }
                    __riscv_vse64_v_u64m2((uint64_t *)(row_next + c), encoded, vl);
                    c += (int)vl;
                }
            } else {
                for (int c = 0; c < cols; ++c) {
                    row_next[c] = 0UL;
                }
            }
        }
    }
}
