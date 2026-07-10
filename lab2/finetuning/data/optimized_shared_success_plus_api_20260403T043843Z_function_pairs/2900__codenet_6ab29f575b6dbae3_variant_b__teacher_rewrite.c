/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2900
 * Dataset record id: teacher::codenet_6ab29f575b6dbae3_variant_b::grounded_direct_v1
 * sample_id: codenet_6ab29f575b6dbae3_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_fission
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
unsigned long long matrix_common_min_digest(const int *a, const int *b, int rows, int cols, int stride) {
    if (!a || !b || rows <= 0 || cols <= 0 || stride < cols) {
        return 0ULL;
    }

    const unsigned long long mod = 1000000007ULL;
    unsigned long long acc = 1ULL;

    for (int br = 0; br < rows; br += 4) {
        for (int bc = 0; bc < cols; bc += 4) {
            unsigned long long block_mix = 0ULL;
            int r_end = (br + 4 < rows) ? (br + 4) : rows;
            int c_end = (bc + 4 < cols) ? (bc + 4) : cols;

            for (int r = br; r < r_end; ++r) {
                for (int c = bc; c < c_end; ++c) {
                    int idx = r * stride + c;
                    int av = a[idx];
                    int bv = b[idx];

                    if (av > 0 && bv > 0) {
                        int common = (av < bv) ? av : bv;
                        long long neighborhood = 0LL;

                        for (int nr = r - 1; nr <= r + 1; ++nr) {
                            if (nr < 0 || nr >= rows) {
                                continue;
                            }
                            for (int nc = c - 1; nc <= c + 1; ++nc) {
                                if (nc < 0 || nc >= cols) {
                                    continue;
                                }
                                int nidx = nr * stride + nc;
                                int na = a[nidx];
                                int nb = b[nidx];
                                if (na > 0) neighborhood += na;
                                if (nb > 0) neighborhood += nb;
                            }
                        }

                        block_mix += (unsigned long long)common * (1ULL + (unsigned long long)(neighborhood % 16LL));
                    }
                }
            }

            if (block_mix == 0ULL) {
                acc = (acc * 131ULL + (unsigned long long)(br + bc + 1)) % mod;
            } else {
                int steps = (int)(block_mix % 7ULL) + 1;
                unsigned long long base = block_mix + (unsigned long long)(br + 1) * (unsigned long long)(bc + 1);
                for (int s = 0; s < steps; ++s) {
                    acc = (acc * (base + (unsigned long long)s + 3ULL)) % mod;
                }
            }
        }
    }

    return acc;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
unsigned long long matrix_common_min_digest(const int *a, const int *b, int rows, int cols, int stride)
{
    if (!a || !b || rows <= 0 || cols <= 0 || stride < cols) {
        return 0ULL;
    }

    const unsigned long long mod = 1000000007ULL;
    unsigned long long acc = 1ULL;

    for (int br = 0; br < rows; br += 4) {
        for (int bc = 0; bc < cols; bc += 4) {
            int r_end = (br + 4 < rows) ? (br + 4) : rows;
            int c_end = (bc + 4 < cols) ? (bc + 4) : cols;
            int w = c_end - bc;
            size_t vl = __riscv_vsetvl_e32m1((size_t)w);
            vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vl);

            for (int r = br; r < r_end; ++r) {
                const int *arow = a + (ptrdiff_t)r * (ptrdiff_t)stride + bc;
                const int *brow = b + (ptrdiff_t)r * (ptrdiff_t)stride + bc;
                vint32m1_t va0 = __riscv_vle32_v_i32m1(arow, vl);
                vint32m1_t vb0 = __riscv_vle32_v_i32m1(brow, vl);

                vint32m1_t common = __riscv_vmin_vv_i32m1(va0, vb0, vl);
                common = __riscv_vmax_vx_i32m1(common, 0, vl);

                vint32m1_t neigh = __riscv_vmv_v_x_i32m1(0, vl);

                for (int nr = r - 1; nr <= r + 1; ++nr) {
                    if ((unsigned)nr >= (unsigned)rows) {
                        continue;
                    }

                    const int *a_nr = a + (ptrdiff_t)nr * (ptrdiff_t)stride + bc;
                    const int *b_nr = b + (ptrdiff_t)nr * (ptrdiff_t)stride + bc;
                    vint32m1_t va = __riscv_vle32_v_i32m1(a_nr, vl);
                    vint32m1_t vb = __riscv_vle32_v_i32m1(b_nr, vl);
                    va = __riscv_vmax_vx_i32m1(va, 0, vl);
                    vb = __riscv_vmax_vx_i32m1(vb, 0, vl);
                    vint32m1_t vcur = __riscv_vadd_vv_i32m1(va, vb, vl);

                    uint32_t left_scalar = 0;
                    if (bc > 0) {
                        int na = a[(ptrdiff_t)nr * (ptrdiff_t)stride + (bc - 1)];
                        int nb = b[(ptrdiff_t)nr * (ptrdiff_t)stride + (bc - 1)];
                        if (na > 0) left_scalar += (uint32_t)na;
                        if (nb > 0) left_scalar += (uint32_t)nb;
                    }

                    uint32_t right_scalar = 0;
                    int rc = bc + w;
                    if (rc < cols) {
                        int na = a[(ptrdiff_t)nr * (ptrdiff_t)stride + rc];
                        int nb = b[(ptrdiff_t)nr * (ptrdiff_t)stride + rc];
                        if (na > 0) right_scalar += (uint32_t)na;
                        if (nb > 0) right_scalar += (uint32_t)nb;
                    }

                    vint32m1_t vleft =
                        __riscv_vslide1up_vx_i32m1(vcur, (int32_t)left_scalar, vl);
                    vint32m1_t vright =
                        __riscv_vslide1down_vx_i32m1(vcur, (int32_t)right_scalar, vl);
                    vint32m1_t hsum = __riscv_vadd_vv_i32m1(vleft, vcur, vl);
                    hsum = __riscv_vadd_vv_i32m1(hsum, vright, vl);
                    neigh = __riscv_vadd_vv_i32m1(neigh, hsum, vl);
                }

                vint32m1_t mod16 = __riscv_vand_vx_i32m1(neigh, 15, vl);
                vint32m1_t scale = __riscv_vadd_vx_i32m1(mod16, 1, vl);

                vint64m2_t common64 = __riscv_vsext_vf2_i64m2(common, vl);
                vint64m2_t scale64 = __riscv_vsext_vf2_i64m2(scale, vl);
                vint64m2_t contrib64 = __riscv_vmul_vv_i64m2(common64, scale64, vl);
                vacc = __riscv_vadd_vv_i64m2(vacc, contrib64, vl);
            }

            vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, 1);
            unsigned long long block_mix =
                (unsigned long long)__riscv_vmv_x_s_i64m1_i64(__riscv_vredsum_vs_i64m2_i64m1(vacc, vzero, vl));

            if (block_mix == 0ULL) {
                acc = (acc * 131ULL + (unsigned long long)(br + bc + 1)) % mod;
            } else {
                int steps = (int)(block_mix % 7ULL) + 1;
                unsigned long long base = block_mix + (unsigned long long)(br + 1) * (unsigned long long)(bc + 1);
                for (int s = 0; s < steps; ++s) {
                    acc = (acc * (base + (unsigned long long)s + 3ULL)) % mod;
                }
            }
        }
    }

    return acc;
}
