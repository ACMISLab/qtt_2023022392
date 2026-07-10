/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2501
 * Dataset record id: teacher::codenet_5a9a39d0f5ee152e_variant_b::grounded_direct_v1
 * sample_id: codenet_5a9a39d0f5ee152e_variant_b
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
unsigned long long blockwise_neighbor_disagreement(
    const int *a,
    const int *b,
    int rows,
    int cols,
    int stride,
    int block_rows,
    int block_cols
) {
    if (!a || !b || rows <= 0 || cols <= 0 || stride < cols) {
        return 0ULL;
    }
    if (block_rows <= 0) {
        block_rows = 8;
    }
    if (block_cols <= 0) {
        block_cols = 8;
    }

    unsigned long long score = 0ULL;

    for (int br = 0; br < rows; br += block_rows) {
        int r_end = br + block_rows;
        if (r_end > rows) {
            r_end = rows;
        }

        for (int bc = 0; bc < cols; bc += block_cols) {
            int c_end = bc + block_cols;
            if (c_end > cols) {
                c_end = cols;
            }

            for (int r = br; r < r_end; ++r) {
                int base = r * stride;
                for (int c = bc; c < c_end; ++c) {
                    int idx = base + c;
                    if (a[idx] != b[idx]) {
                        int rr0 = (r > 0) ? (r - 1) : r;
                        int rr1 = (r + 1 < rows) ? (r + 1) : r;
                        int cc0 = (c > 0) ? (c - 1) : c;
                        int cc1 = (c + 1 < cols) ? (c + 1) : c;

                        unsigned int local = 0U;
                        for (int rr = rr0; rr <= rr1; ++rr) {
                            int nbase = rr * stride;
                            for (int cc = cc0; cc <= cc1; ++cc) {
                                int nidx = nbase + cc;
                                local += (unsigned int)(a[nidx] != b[nidx]);
                            }
                        }

                        score += 1ULL + (unsigned long long)local;
                    }
                }
            }
        }
    }

    return score;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
unsigned long long blockwise_neighbor_disagreement(const int *a, const int *b, int rows, int cols, int stride, int block_rows, int block_cols)
{
    if (!a || !b || rows <= 0 || cols <= 0 || stride < cols) {
        return 0ULL;
    }
    if (block_rows <= 0) {
        block_rows = 8;
    }
    if (block_cols <= 0) {
        block_cols = 8;
    }

    if (cols < 3) {
        unsigned long long score = 0ULL;
        for (int r = 0; r < rows; ++r) {
            int base = r * stride;
            for (int c = 0; c < cols; ++c) {
                int idx = base + c;
                if (a[idx] != b[idx]) {
                    int rr0 = (r > 0) ? (r - 1) : r;
                    int rr1 = (r + 1 < rows) ? (r + 1) : r;
                    int cc0 = (c > 0) ? (c - 1) : c;
                    int cc1 = (c + 1 < cols) ? (c + 1) : c;

                    unsigned int local = 0U;
                    for (int rr = rr0; rr <= rr1; ++rr) {
                        int nbase = rr * stride;
                        for (int cc = cc0; cc <= cc1; ++cc) {
                            int nidx = nbase + cc;
                            local += (unsigned int)(a[nidx] != b[nidx]);
                        }
                    }
                    score += 1ULL + (unsigned long long)local;
                }
            }
        }
        return score;
    }

    const int interior_len = cols - 2;
    const size_t vl = __riscv_vsetvl_e32m1((size_t)interior_len);
    const vint32m1_t vzero32 = __riscv_vmv_v_x_i32m1(0, vl);
    vint64m2_t vsum = __riscv_vmv_v_x_i64m2(0, vl);

    unsigned long long score_scalar = 0ULL;

    for (int r = 0; r < rows; ++r) {
        const int *a_prev = (r > 0) ? (a + (r - 1) * stride) : 0;
        const int *b_prev = (r > 0) ? (b + (r - 1) * stride) : 0;
        const int *a_cur = a + r * stride;
        const int *b_cur = b + r * stride;
        const int *a_next = (r + 1 < rows) ? (a + (r + 1) * stride) : 0;
        const int *b_next = (r + 1 < rows) ? (b + (r + 1) * stride) : 0;

        for (int c_edge = 0; c_edge <= cols - 1; c_edge += (cols - 1)) {
            int idx = r * stride + c_edge;
            if (a[idx] != b[idx]) {
                int rr0 = (r > 0) ? (r - 1) : r;
                int rr1 = (r + 1 < rows) ? (r + 1) : r;
                int cc0 = (c_edge > 0) ? (c_edge - 1) : c_edge;
                int cc1 = (c_edge + 1 < cols) ? (c_edge + 1) : c_edge;
                unsigned int local = 0U;
                for (int rr = rr0; rr <= rr1; ++rr) {
                    int nbase = rr * stride;
                    for (int cc = cc0; cc <= cc1; ++cc) {
                        int nidx = nbase + cc;
                        local += (unsigned int)(a[nidx] != b[nidx]);
                    }
                }
                score_scalar += 1ULL + (unsigned long long)local;
            }
        }

        int offset = 0;
        for (; offset + (int)vl <= interior_len; offset += (int)vl) {
            const int c = 1 + offset;

            vint32m1_t h_prev = vzero32;
            if (a_prev) {
                vint32m1_t ap0 = __riscv_vle32_v_i32m1((const int32_t *)(a_prev + c - 1), vl);
                vint32m1_t bp0 = __riscv_vle32_v_i32m1((const int32_t *)(b_prev + c - 1), vl);
                vint32m1_t ap1 = __riscv_vle32_v_i32m1((const int32_t *)(a_prev + c), vl);
                vint32m1_t bp1 = __riscv_vle32_v_i32m1((const int32_t *)(b_prev + c), vl);
                vint32m1_t ap2 = __riscv_vle32_v_i32m1((const int32_t *)(a_prev + c + 1), vl);
                vint32m1_t bp2 = __riscv_vle32_v_i32m1((const int32_t *)(b_prev + c + 1), vl);

                vbool32_t m0 = __riscv_vmsne_vv_i32m1_b32(ap0, bp0, vl);
                vbool32_t m1 = __riscv_vmsne_vv_i32m1_b32(ap1, bp1, vl);
                vbool32_t m2 = __riscv_vmsne_vv_i32m1_b32(ap2, bp2, vl);
                vint32m1_t v0 = __riscv_vmerge_vxm_i32m1(vzero32, 1, m0, vl);
                vint32m1_t v1 = __riscv_vmerge_vxm_i32m1(vzero32, 1, m1, vl);
                vint32m1_t v2 = __riscv_vmerge_vxm_i32m1(vzero32, 1, m2, vl);
                h_prev = __riscv_vadd_vv_i32m1(__riscv_vadd_vv_i32m1(v0, v1, vl), v2, vl);
            }

            vint32m1_t ac0 = __riscv_vle32_v_i32m1((const int32_t *)(a_cur + c - 1), vl);
            vint32m1_t bc0 = __riscv_vle32_v_i32m1((const int32_t *)(b_cur + c - 1), vl);
            vint32m1_t ac1 = __riscv_vle32_v_i32m1((const int32_t *)(a_cur + c), vl);
            vint32m1_t bc1 = __riscv_vle32_v_i32m1((const int32_t *)(b_cur + c), vl);
            vint32m1_t ac2 = __riscv_vle32_v_i32m1((const int32_t *)(a_cur + c + 1), vl);
            vint32m1_t bc2 = __riscv_vle32_v_i32m1((const int32_t *)(b_cur + c + 1), vl);
            vbool32_t cm0 = __riscv_vmsne_vv_i32m1_b32(ac0, bc0, vl);
            vbool32_t cm1 = __riscv_vmsne_vv_i32m1_b32(ac1, bc1, vl);
            vbool32_t cm2 = __riscv_vmsne_vv_i32m1_b32(ac2, bc2, vl);
            vint32m1_t cv0 = __riscv_vmerge_vxm_i32m1(vzero32, 1, cm0, vl);
            vint32m1_t cv1 = __riscv_vmerge_vxm_i32m1(vzero32, 1, cm1, vl);
            vint32m1_t cv2 = __riscv_vmerge_vxm_i32m1(vzero32, 1, cm2, vl);
            vint32m1_t h_cur = __riscv_vadd_vv_i32m1(__riscv_vadd_vv_i32m1(cv0, cv1, vl), cv2, vl);

            vint32m1_t h_next = vzero32;
            if (a_next) {
                vint32m1_t an0 = __riscv_vle32_v_i32m1((const int32_t *)(a_next + c - 1), vl);
                vint32m1_t bn0 = __riscv_vle32_v_i32m1((const int32_t *)(b_next + c - 1), vl);
                vint32m1_t an1 = __riscv_vle32_v_i32m1((const int32_t *)(a_next + c), vl);
                vint32m1_t bn1 = __riscv_vle32_v_i32m1((const int32_t *)(b_next + c), vl);
                vint32m1_t an2 = __riscv_vle32_v_i32m1((const int32_t *)(a_next + c + 1), vl);
                vint32m1_t bn2 = __riscv_vle32_v_i32m1((const int32_t *)(b_next + c + 1), vl);

                vbool32_t m0 = __riscv_vmsne_vv_i32m1_b32(an0, bn0, vl);
                vbool32_t m1 = __riscv_vmsne_vv_i32m1_b32(an1, bn1, vl);
                vbool32_t m2 = __riscv_vmsne_vv_i32m1_b32(an2, bn2, vl);
                vint32m1_t v0 = __riscv_vmerge_vxm_i32m1(vzero32, 1, m0, vl);
                vint32m1_t v1 = __riscv_vmerge_vxm_i32m1(vzero32, 1, m1, vl);
                vint32m1_t v2 = __riscv_vmerge_vxm_i32m1(vzero32, 1, m2, vl);
                h_next = __riscv_vadd_vv_i32m1(__riscv_vadd_vv_i32m1(v0, v1, vl), v2, vl);
            }

            vint32m1_t local = __riscv_vadd_vv_i32m1(__riscv_vadd_vv_i32m1(h_prev, h_cur, vl), h_next, vl);
            vint32m1_t lp1 = __riscv_vadd_vx_i32m1(local, 1, vl);
            vint32m1_t contrib = __riscv_vmul_vv_i32m1(lp1, cv1, vl);
            vsum = __riscv_vadd_vv_i64m2(vsum, __riscv_vwadd_vx_i64m2(contrib, 0, vl), vl);
        }

        for (int c = 1 + offset; c < cols - 1; ++c) {
            int idx = r * stride + c;
            if (a[idx] != b[idx]) {
                int rr0 = (r > 0) ? (r - 1) : r;
                int rr1 = (r + 1 < rows) ? (r + 1) : r;
                unsigned int local = 0U;
                for (int rr = rr0; rr <= rr1; ++rr) {
                    int nbase = rr * stride;
                    for (int cc = c - 1; cc <= c + 1; ++cc) {
                        int nidx = nbase + cc;
                        local += (unsigned int)(a[nidx] != b[nidx]);
                    }
                }
                score_scalar += 1ULL + (unsigned long long)local;
            }
        }
    }

    vint64m1_t red = __riscv_vredsum_vs_i64m2_i64m1(vsum, __riscv_vmv_v_x_i64m1(0, 1), vl);
    unsigned long long score_vec = (unsigned long long)__riscv_vmv_x_s_i64m1_i64(red);
    return score_vec + score_scalar;
}
