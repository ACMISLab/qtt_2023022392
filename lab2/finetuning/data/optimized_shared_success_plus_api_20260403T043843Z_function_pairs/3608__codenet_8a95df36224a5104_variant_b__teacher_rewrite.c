/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3608
 * Dataset record id: teacher::codenet_8a95df36224a5104_variant_b::grounded_direct_v1
 * sample_id: codenet_8a95df36224a5104_variant_b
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
int neighborhood_diff_gcd_sum(const int *src, int rows, int cols, int *dst) {
    if (src == 0 || dst == 0 || rows <= 0 || cols <= 0) {
        return 0;
    }

    int offsets[4][2] = { {-1, 0}, {1, 0}, {0, -1}, {0, 1} };
    int r = 0;
    int total = 0;

    while (r < rows) {
        int c = 0;
        while (c < cols) {
            int base = src[r * cols + c];
            if (base < 0) {
                base = -base;
            }

            int acc = 0;
            int k = 0;
            while (k < 4) {
                int nr = r + offsets[k][0];
                int nc = c + offsets[k][1];

                if (nr >= 0 && nr < rows && nc >= 0 && nc < cols) {
                    int other = src[nr * cols + nc];
                    if (other < 0) {
                        other = -other;
                    }

                    int maxv = (base > other) ? base : other;
                    int minv = (base > other) ? other : base;

                    if (minv == 0) {
                        acc += maxv;
                    } else {
                        int diff = maxv - minv;
                        while (diff != 0) {
                            if (diff < minv) {
                                maxv = minv;
                                minv = diff;
                            } else {
                                maxv = diff;
                            }
                            diff = maxv - minv;
                        }
                        acc += minv;
                    }
                }

                k++;
            }

            dst[r * cols + c] = acc;
            total += acc;
            c++;
        }
        r++;
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int neighborhood_diff_gcd_sum(const int *src, int rows, int cols, int *dst)
{
    if (src == 0 || dst == 0 || rows <= 0 || cols <= 0) {
        return 0;
    }

    const int offsets[4][2] = { {-1, 0}, {1, 0}, {0, -1}, {0, 1} };
    int total = 0;

    if (rows < 3 || cols < 3) {
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < cols; ++c) {
                int base = src[r * cols + c];
                if (base < 0) base = -base;

                int acc = 0;
                for (int k = 0; k < 4; ++k) {
                    int nr = r + offsets[k][0];
                    int nc = c + offsets[k][1];
                    if (nr >= 0 && nr < rows && nc >= 0 && nc < cols) {
                        int other = src[nr * cols + nc];
                        if (other < 0) other = -other;

                        int maxv = (base > other) ? base : other;
                        int minv = (base > other) ? other : base;
                        if (minv == 0) {
                            acc += maxv;
                        } else {
                            int diff = maxv - minv;
                            while (diff != 0) {
                                if (diff < minv) {
                                    maxv = minv;
                                    minv = diff;
                                } else {
                                    maxv = diff;
                                }
                                diff = maxv - minv;
                            }
                            acc += minv;
                        }
                    }
                }

                dst[r * cols + c] = acc;
                total += acc;
            }
        }
    }

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    const int vlmax_i = (int)vlmax;
    vint32m1_t vzero32 = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vtot32 = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int r = 0; r < rows; ++r) {
        if (r == 0 || r == rows - 1) {
            for (int c = 0; c < cols; ++c) {
                int base = src[r * cols + c];
                if (base < 0) base = -base;

                int acc = 0;
                for (int k = 0; k < 4; ++k) {
                    int nr = r + offsets[k][0];
                    int nc = c + offsets[k][1];
                    if (nr >= 0 && nr < rows && nc >= 0 && nc < cols) {
                        int other = src[nr * cols + nc];
                        if (other < 0) other = -other;

                        int maxv = (base > other) ? base : other;
                        int minv = (base > other) ? other : base;
                        if (minv == 0) {
                            acc += maxv;
                        } else {
                            int diff = maxv - minv;
                            while (diff != 0) {
                                if (diff < minv) {
                                    maxv = minv;
                                    minv = diff;
                                } else {
                                    maxv = diff;
                                }
                                diff = maxv - minv;
                            }
                            acc += minv;
                        }
                    }
                }

                dst[r * cols + c] = acc;
                total += acc;
            }
            continue;
        }

        {
            int c = 0;
            int base = src[r * cols + c];
            if (base < 0) base = -base;

            int acc = 0;
            for (int k = 0; k < 4; ++k) {
                int nr = r + offsets[k][0];
                int nc = c + offsets[k][1];
                if (nr >= 0 && nr < rows && nc >= 0 && nc < cols) {
                    int other = src[nr * cols + nc];
                    if (other < 0) other = -other;

                    int maxv = (base > other) ? base : other;
                    int minv = (base > other) ? other : base;
                    if (minv == 0) {
                        acc += maxv;
                    } else {
                        int diff = maxv - minv;
                        while (diff != 0) {
                            if (diff < minv) {
                                maxv = minv;
                                minv = diff;
                            } else {
                                maxv = diff;
                            }
                            diff = maxv - minv;
                        }
                        acc += minv;
                    }
                }
            }

            dst[r * cols + c] = acc;
            total += acc;
        }

        const int32_t *row = (const int32_t *)(src + r * cols);
        const int32_t *row_up = row - cols;
        const int32_t *row_dn = row + cols;
        int32_t *dst_row = (int32_t *)(dst + r * cols);

        int c = 1;
        for (; c + vlmax_i <= cols - 1; c += vlmax_i) {
            const size_t vl = vlmax;

            vint32m1_t vbase = __riscv_vle32_v_i32m1(row + c, vl);
            vint32m1_t vup = __riscv_vle32_v_i32m1(row_up + c, vl);
            vint32m1_t vdn = __riscv_vle32_v_i32m1(row_dn + c, vl);
            vint32m1_t vlt = __riscv_vle32_v_i32m1(row + (c - 1), vl);
            vint32m1_t vrt = __riscv_vle32_v_i32m1(row + (c + 1), vl);

            vbool32_t mbase_neg = __riscv_vmslt_vx_i32m1_b32(vbase, 0, vl);
            vbool32_t mup_neg = __riscv_vmslt_vx_i32m1_b32(vup, 0, vl);
            vbool32_t mdn_neg = __riscv_vmslt_vx_i32m1_b32(vdn, 0, vl);
            vbool32_t mlt_neg = __riscv_vmslt_vx_i32m1_b32(vlt, 0, vl);
            vbool32_t mrt_neg = __riscv_vmslt_vx_i32m1_b32(vrt, 0, vl);

            vint32m1_t vbase_abs = __riscv_vmerge_vvm_i32m1(
                vbase, __riscv_vsub_vv_i32m1(vzero32, vbase, vl), mbase_neg, vl);
            vint32m1_t vup_abs = __riscv_vmerge_vvm_i32m1(
                vup, __riscv_vsub_vv_i32m1(vzero32, vup, vl), mup_neg, vl);
            vint32m1_t vdn_abs = __riscv_vmerge_vvm_i32m1(
                vdn, __riscv_vsub_vv_i32m1(vzero32, vdn, vl), mdn_neg, vl);
            vint32m1_t vlt_abs = __riscv_vmerge_vvm_i32m1(
                vlt, __riscv_vsub_vv_i32m1(vzero32, vlt, vl), mlt_neg, vl);
            vint32m1_t vrt_abs = __riscv_vmerge_vvm_i32m1(
                vrt, __riscv_vsub_vv_i32m1(vzero32, vrt, vl), mrt_neg, vl);

            vint32m1_t a0 = vbase_abs;
            vint32m1_t b0 = vup_abs;
            while (1) {
                vbool32_t m = __riscv_vmsne_vx_i32m1_b32(b0, 0, vl);
                if (__riscv_vcpop_m_b32(m, vl) == 0) break;
                vint32m1_t t = __riscv_vrem_vv_i32m1_m(m, a0, b0, vl);
                a0 = __riscv_vmerge_vvm_i32m1(a0, b0, m, vl);
                b0 = __riscv_vmerge_vvm_i32m1(b0, t, m, vl);
            }
            vint32m1_t gup = a0;

            vint32m1_t a1 = vbase_abs;
            vint32m1_t b1 = vdn_abs;
            while (1) {
                vbool32_t m = __riscv_vmsne_vx_i32m1_b32(b1, 0, vl);
                if (__riscv_vcpop_m_b32(m, vl) == 0) break;
                vint32m1_t t = __riscv_vrem_vv_i32m1_m(m, a1, b1, vl);
                a1 = __riscv_vmerge_vvm_i32m1(a1, b1, m, vl);
                b1 = __riscv_vmerge_vvm_i32m1(b1, t, m, vl);
            }
            vint32m1_t gdn = a1;

            vint32m1_t a2 = vbase_abs;
            vint32m1_t b2 = vlt_abs;
            while (1) {
                vbool32_t m = __riscv_vmsne_vx_i32m1_b32(b2, 0, vl);
                if (__riscv_vcpop_m_b32(m, vl) == 0) break;
                vint32m1_t t = __riscv_vrem_vv_i32m1_m(m, a2, b2, vl);
                a2 = __riscv_vmerge_vvm_i32m1(a2, b2, m, vl);
                b2 = __riscv_vmerge_vvm_i32m1(b2, t, m, vl);
            }
            vint32m1_t glt = a2;

            vint32m1_t a3 = vbase_abs;
            vint32m1_t b3 = vrt_abs;
            while (1) {
                vbool32_t m = __riscv_vmsne_vx_i32m1_b32(b3, 0, vl);
                if (__riscv_vcpop_m_b32(m, vl) == 0) break;
                vint32m1_t t = __riscv_vrem_vv_i32m1_m(m, a3, b3, vl);
                a3 = __riscv_vmerge_vvm_i32m1(a3, b3, m, vl);
                b3 = __riscv_vmerge_vvm_i32m1(b3, t, m, vl);
            }
            vint32m1_t grt = a3;

            vint32m1_t vacc = __riscv_vadd_vv_i32m1(gup, gdn, vl);
            vacc = __riscv_vadd_vv_i32m1(vacc, glt, vl);
            vacc = __riscv_vadd_vv_i32m1(vacc, grt, vl);

            __riscv_vse32_v_i32m1(dst_row + c, vacc, vl);
            vtot32 = __riscv_vadd_vv_i32m1(vtot32, vacc, vl);
        }

        for (; c < cols - 1; ++c) {
            int base = src[r * cols + c];
            if (base < 0) base = -base;

            int acc = 0;
            int other;

            other = src[(r - 1) * cols + c];
            if (other < 0) other = -other;
            {
                int maxv = (base > other) ? base : other;
                int minv = (base > other) ? other : base;
                if (minv == 0) {
                    acc += maxv;
                } else {
                    int diff = maxv - minv;
                    while (diff != 0) {
                        if (diff < minv) {
                            maxv = minv;
                            minv = diff;
                        } else {
                            maxv = diff;
                        }
                        diff = maxv - minv;
                    }
                    acc += minv;
                }
            }

            other = src[(r + 1) * cols + c];
            if (other < 0) other = -other;
            {
                int maxv = (base > other) ? base : other;
                int minv = (base > other) ? other : base;
                if (minv == 0) {
                    acc += maxv;
                } else {
                    int diff = maxv - minv;
                    while (diff != 0) {
                        if (diff < minv) {
                            maxv = minv;
                            minv = diff;
                        } else {
                            maxv = diff;
                        }
                        diff = maxv - minv;
                    }
                    acc += minv;
                }
            }

            other = src[r * cols + (c - 1)];
            if (other < 0) other = -other;
            {
                int maxv = (base > other) ? base : other;
                int minv = (base > other) ? other : base;
                if (minv == 0) {
                    acc += maxv;
                } else {
                    int diff = maxv - minv;
                    while (diff != 0) {
                        if (diff < minv) {
                            maxv = minv;
                            minv = diff;
                        } else {
                            maxv = diff;
                        }
                        diff = maxv - minv;
                    }
                    acc += minv;
                }
            }

            other = src[r * cols + (c + 1)];
            if (other < 0) other = -other;
            {
                int maxv = (base > other) ? base : other;
                int minv = (base > other) ? other : base;
                if (minv == 0) {
                    acc += maxv;
                } else {
                    int diff = maxv - minv;
                    while (diff != 0) {
                        if (diff < minv) {
                            maxv = minv;
                            minv = diff;
                        } else {
                            maxv = diff;
                        }
                        diff = maxv - minv;
                    }
                    acc += minv;
                }
            }

            dst[r * cols + c] = acc;
            total += acc;
        }

        {
            int cc = cols - 1;
            int base = src[r * cols + cc];
            if (base < 0) base = -base;

            int acc = 0;
            for (int k = 0; k < 4; ++k) {
                int nr = r + offsets[k][0];
                int nc = cc + offsets[k][1];
                if (nr >= 0 && nr < rows && nc >= 0 && nc < cols) {
                    int other = src[nr * cols + nc];
                    if (other < 0) other = -other;

                    int maxv = (base > other) ? base : other;
                    int minv = (base > other) ? other : base;
                    if (minv == 0) {
                        acc += maxv;
                    } else {
                        int diff = maxv - minv;
                        while (diff != 0) {
                            if (diff < minv) {
                                maxv = minv;
                                minv = diff;
                            } else {
                                maxv = diff;
                            }
                            diff = maxv - minv;
                        }
                        acc += minv;
                    }
                }
            }

            dst[r * cols + cc] = acc;
            total += acc;
        }
    }

    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vtot32, vzero32, vlmax);
    int32_t interior_sum = 0;
    __riscv_vse32_v_i32m1(&interior_sum, vred, 1);
    total += (int)interior_sum;

    return total;
}
