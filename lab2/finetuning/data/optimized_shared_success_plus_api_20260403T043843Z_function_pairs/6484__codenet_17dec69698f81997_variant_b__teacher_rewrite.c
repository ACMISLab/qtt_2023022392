/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6484
 * Dataset record id: teacher::codenet_17dec69698f81997_variant_b::invalid_symbol_blacklist_retry_v1
 * sample_id: codenet_17dec69698f81997_variant_b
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
int count_smooth_partitioned_blocks(const int *matrix, int rows, int cols, int block_h, int block_w, int max_variation)
{
    if (matrix == 0 || rows <= 0 || cols <= 0 || block_h <= 0 || block_w <= 0) {
        return 0;
    }
    if (block_h > rows || block_w > cols || block_w > 20) {
        return 0;
    }

    int matched = 0;
    for (int r0 = 0; r0 <= rows - block_h; ++r0) {
        for (int c0 = 0; c0 <= cols - block_w; ++c0) {
            int block_ok = 1;

            for (int r = 0; r < block_h; ++r) {
                int row_ok = 0;
                unsigned int limit = 1u << block_w;

                for (unsigned int mask = 0; mask < limit; ++mask) {
                    int pre1 = 0, pre2 = 0;
                    int has1 = 0, has2 = 0;
                    int valid = 1;

                    for (int c = 0; c < block_w; ++c) {
                        int v = matrix[(r0 + r) * cols + (c0 + c)];
                        if ((mask & (1u << c)) != 0u) {
                            if (has1 && v < pre1) {
                                valid = 0;
                                break;
                            }
                            pre1 = v;
                            has1 = 1;
                        } else {
                            if (has2 && v < pre2) {
                                valid = 0;
                                break;
                            }
                            pre2 = v;
                            has2 = 1;
                        }
                    }

                    if (valid) {
                        row_ok = 1;
                        break;
                    }
                }

                if (!row_ok) {
                    block_ok = 0;
                    break;
                }
            }

            if (block_ok) {
                long long variation = 0;
                for (int r = 1; r < block_h; ++r) {
                    for (int c = 1; c < block_w; ++c) {
                        int cur = matrix[(r0 + r) * cols + (c0 + c)];
                        int up = matrix[(r0 + r - 1) * cols + (c0 + c)];
                        int left = matrix[(r0 + r) * cols + (c0 + c - 1)];
                        int diag = matrix[(r0 + r - 1) * cols + (c0 + c - 1)];

                        int d1 = cur - up;
                        int d2 = cur - left;
                        int d3 = cur - diag;
                        if (d1 < 0) d1 = -d1;
                        if (d2 < 0) d2 = -d2;
                        if (d3 < 0) d3 = -d3;

                        variation += d1 + d2 + d3;
                    }
                }

                if (variation <= (long long)max_variation) {
                    ++matched;
                }
            }
        }
    }

    return matched;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_smooth_partitioned_blocks(const int *matrix, int rows, int cols, int block_h, int block_w, int max_variation)
{
    if (matrix == 0 || rows <= 0 || cols <= 0 || block_h <= 0 || block_w <= 0) {
        return 0;
    }
    if (block_h > rows || block_w > cols || block_w > 20) {
        return 0;
    }

    int matched = 0;
    for (int r0 = 0; r0 <= rows - block_h; ++r0) {
        for (int c0 = 0; c0 <= cols - block_w; ++c0) {
            int block_ok = 1;

            for (int r = 0; r < block_h; ++r) {
                int row_ok = 0;
                unsigned int limit = 1u << block_w;

                for (unsigned int mask = 0; mask < limit; ++mask) {
                    int pre1 = 0, pre2 = 0;
                    int has1 = 0, has2 = 0;
                    int valid = 1;

                    for (int c = 0; c < block_w; ++c) {
                        int v = matrix[(r0 + r) * cols + (c0 + c)];
                        if ((mask & (1u << c)) != 0u) {
                            if (has1 && v < pre1) {
                                valid = 0;
                                break;
                            }
                            pre1 = v;
                            has1 = 1;
                        } else {
                            if (has2 && v < pre2) {
                                valid = 0;
                                break;
                            }
                            pre2 = v;
                            has2 = 1;
                        }
                    }

                    if (valid) {
                        row_ok = 1;
                        break;
                    }
                }

                if (!row_ok) {
                    block_ok = 0;
                    break;
                }
            }

            if (block_ok) {
                size_t vlmax = __riscv_vsetvl_e32m1((size_t)(block_w > 1 ? (block_w - 1) : 1));
                vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);
                const vint32m1_t vzero32 = __riscv_vmv_v_x_i32m1(0, vlmax);
                vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vlmax);

                for (int r = 1; r < block_h; ++r) {
                    int row_cur = (r0 + r) * cols + c0;
                    int row_up = (r0 + r - 1) * cols + c0;
                    int c = 1;

                    while (c < block_w) {
                        int remaining = block_w - c;
                        int chunk = (int)vlmax;
                        if (chunk > remaining) {
                            chunk = remaining;
                        }
                        vbool32_t m = __riscv_vmsltu_vx_u32m1_b32(vid, (unsigned)chunk, vlmax);

                        vint32m1_t vcur = __riscv_vle32_v_i32m1_m(m, (const int32_t *)(matrix + row_cur + c), vlmax);
                        vint32m1_t vup = __riscv_vle32_v_i32m1_m(m, (const int32_t *)(matrix + row_up + c), vlmax);
                        vint32m1_t vleft = __riscv_vle32_v_i32m1_m(m, (const int32_t *)(matrix + row_cur + c - 1), vlmax);
                        vint32m1_t vdiag = __riscv_vle32_v_i32m1_m(m, (const int32_t *)(matrix + row_up + c - 1), vlmax);

                        vcur = __riscv_vmerge_vvm_i32m1(vzero32, vcur, m, vlmax);
                        vup = __riscv_vmerge_vvm_i32m1(vzero32, vup, m, vlmax);
                        vleft = __riscv_vmerge_vvm_i32m1(vzero32, vleft, m, vlmax);
                        vdiag = __riscv_vmerge_vvm_i32m1(vzero32, vdiag, m, vlmax);

                        vint32m1_t vd1 = __riscv_vsub_vv_i32m1(vcur, vup, vlmax);
                        vint32m1_t vd2 = __riscv_vsub_vv_i32m1(vcur, vleft, vlmax);
                        vint32m1_t vd3 = __riscv_vsub_vv_i32m1(vcur, vdiag, vlmax);

                        vbool32_t m1 = __riscv_vmslt_vx_i32m1_b32(vd1, 0, vlmax);
                        vbool32_t m2 = __riscv_vmslt_vx_i32m1_b32(vd2, 0, vlmax);
                        vbool32_t m3 = __riscv_vmslt_vx_i32m1_b32(vd3, 0, vlmax);

                        vint32m1_t vneg1 = __riscv_vrsub_vx_i32m1(vd1, 0, vlmax);
                        vint32m1_t vneg2 = __riscv_vrsub_vx_i32m1(vd2, 0, vlmax);
                        vint32m1_t vneg3 = __riscv_vrsub_vx_i32m1(vd3, 0, vlmax);

                        vd1 = __riscv_vmerge_vvm_i32m1(vd1, vneg1, m1, vlmax);
                        vd2 = __riscv_vmerge_vvm_i32m1(vd2, vneg2, m2, vlmax);
                        vd3 = __riscv_vmerge_vvm_i32m1(vd3, vneg3, m3, vlmax);

                        vint32m1_t vsum = __riscv_vadd_vv_i32m1(vd1, vd2, vlmax);
                        vsum = __riscv_vadd_vv_i32m1(vsum, vd3, vlmax);

                        vint64m2_t vsum64 = __riscv_vwadd_vx_i64m2(vsum, 0, vlmax);
                        vacc = __riscv_vadd_vv_i64m2(vacc, vsum64, vlmax);

                        c += chunk;
                    }
                }

                const vint64m1_t vzero64 = __riscv_vmv_v_x_i64m1(0, vlmax);
                vint64m1_t red = __riscv_vredsum_vs_i64m2_i64m1(vacc, vzero64, vlmax);
                long long variation = (long long)__riscv_vmv_x_s_i64m1_i64(red);

                if (variation <= (long long)max_variation) {
                    ++matched;
                }
            }
        }
    }

    return matched;
}
