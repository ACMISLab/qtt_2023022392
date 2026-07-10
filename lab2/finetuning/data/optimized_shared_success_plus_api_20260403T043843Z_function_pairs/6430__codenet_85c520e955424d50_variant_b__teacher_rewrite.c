/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6430
 * Dataset record id: teacher::codenet_85c520e955424d50_variant_b::minimal_main_loop_v1
 * sample_id: codenet_85c520e955424d50_variant_b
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
long long collatz_neighborhood_sweep(const unsigned int *src, unsigned int *dst, int rows, int cols, int src_stride, int dst_stride, unsigned int max_steps) {
    if (!src || !dst || rows <= 0 || cols <= 0 || src_stride < cols || dst_stride < cols) {
        return 0;
    }

    long long total_steps = 0;
    int r = 0;
    while (r < rows) {
        int c = 0;
        while (c < cols) {
            unsigned long long neighbor_sum = 0;
            int rr = r - 1;
            while (rr <= r + 1) {
                int cc = c - 1;
                while (cc <= c + 1) {
                    if (rr >= 0 && rr < rows && cc >= 0 && cc < cols) {
                        neighbor_sum += (unsigned long long)src[rr * src_stride + cc];
                    }
                    cc++;
                }
                rr++;
            }

            unsigned long long value = ((unsigned long long)src[r * src_stride + c] + neighbor_sum) >> 1;
            unsigned int steps = 0;
            while (value != 1ULL && steps < max_steps) {
                if (value & 1ULL) {
                    value = value * 3ULL + 1ULL;
                } else {
                    value >>= 1;
                }
                steps++;
            }

            dst[r * dst_stride + c] = (unsigned int)value;
            total_steps += (long long)steps;
            c++;
        }
        r++;
    }

    return total_steps;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long collatz_neighborhood_sweep(const unsigned int *src, unsigned int *dst, int rows, int cols, int src_stride, int dst_stride, unsigned int max_steps)
{
    if (!src || !dst || rows <= 0 || cols <= 0 || src_stride < cols || dst_stride < cols) {
        return 0;
    }

    long long total_steps = 0;

    for (int r = 0; r < rows; ++r) {
        if (r == 0 || r == rows - 1 || cols < 3) {
            for (int c = 0; c < cols; ++c) {
                unsigned long long neighbor_sum = 0ULL;
                for (int rr = r - 1; rr <= r + 1; ++rr) {
                    if ((unsigned)rr >= (unsigned)rows) {
                        continue;
                    }
                    const unsigned int *srow = src + rr * src_stride;
                    for (int cc = c - 1; cc <= c + 1; ++cc) {
                        if ((unsigned)cc < (unsigned)cols) {
                            neighbor_sum += (unsigned long long)srow[cc];
                        }
                    }
                }

                unsigned long long value =
                    ((unsigned long long)src[r * src_stride + c] + neighbor_sum) >> 1;

                unsigned int steps = 0;
                while (value != 1ULL && steps < max_steps) {
                    if (value & 1ULL) {
                        value = value * 3ULL + 1ULL;
                    } else {
                        value >>= 1;
                    }
                    ++steps;
                }

                dst[r * dst_stride + c] = (unsigned int)value;
                total_steps += (long long)steps;
            }
            continue;
        }

        const uint32_t *rowm = (const uint32_t *)(src + (r - 1) * src_stride);
        const uint32_t *row0 = (const uint32_t *)(src + r * src_stride);
        const uint32_t *rowp = (const uint32_t *)(src + (r + 1) * src_stride);
        uint32_t *dstrow = (uint32_t *)(dst + r * dst_stride);

        {
            int c = 0;
            unsigned long long neighbor_sum = 0ULL;
            for (int rr = r - 1; rr <= r + 1; ++rr) {
                if ((unsigned)rr >= (unsigned)rows) {
                    continue;
                }
                const unsigned int *srow = src + rr * src_stride;
                for (int cc = c - 1; cc <= c + 1; ++cc) {
                    if ((unsigned)cc < (unsigned)cols) {
                        neighbor_sum += (unsigned long long)srow[cc];
                    }
                }
            }

            unsigned long long value =
                ((unsigned long long)src[r * src_stride + c] + neighbor_sum) >> 1;

            unsigned int steps = 0;
            while (value != 1ULL && steps < max_steps) {
                if (value & 1ULL) {
                    value = value * 3ULL + 1ULL;
                } else {
                    value >>= 1;
                }
                ++steps;
            }

            dstrow[c] = (uint32_t)value;
            total_steps += (long long)steps;
        }

        int c = 1;
        const int c_end = cols - 1;
        const int interior = cols - 2;
        size_t vlmax = __riscv_vsetvl_e32m1((size_t)interior);
        vuint64m2_t vacc = __riscv_vmv_v_x_u64m2(0ULL, vlmax);

        while (c + (int)vlmax <= c_end) {
            size_t vl = vlmax;

            vuint32m1_t rml = __riscv_vle32_v_u32m1(rowm + (c - 1), vl);
            vuint32m1_t rmm = __riscv_vle32_v_u32m1(rowm + c, vl);
            vuint32m1_t rmr = __riscv_vle32_v_u32m1(rowm + (c + 1), vl);

            vuint32m1_t r0l = __riscv_vle32_v_u32m1(row0 + (c - 1), vl);
            vuint32m1_t r0m = __riscv_vle32_v_u32m1(row0 + c, vl);
            vuint32m1_t r0r = __riscv_vle32_v_u32m1(row0 + (c + 1), vl);

            vuint32m1_t rpl = __riscv_vle32_v_u32m1(rowp + (c - 1), vl);
            vuint32m1_t rpm = __riscv_vle32_v_u32m1(rowp + c, vl);
            vuint32m1_t rpr = __riscv_vle32_v_u32m1(rowp + (c + 1), vl);

            vuint64m2_t sum_rm = __riscv_vwaddu_vv_u64m2(rml, rmm, vl);
            sum_rm = __riscv_vadd_vv_u64m2(sum_rm, __riscv_vwaddu_vx_u64m2(rmr, 0u, vl), vl);

            vuint64m2_t sum_r0 = __riscv_vwaddu_vv_u64m2(r0l, r0m, vl);
            sum_r0 = __riscv_vadd_vv_u64m2(sum_r0, __riscv_vwaddu_vx_u64m2(r0r, 0u, vl), vl);

            vuint64m2_t sum_rp = __riscv_vwaddu_vv_u64m2(rpl, rpm, vl);
            sum_rp = __riscv_vadd_vv_u64m2(sum_rp, __riscv_vwaddu_vx_u64m2(rpr, 0u, vl), vl);

            vuint64m2_t neighbor_sum = __riscv_vadd_vv_u64m2(sum_rm, sum_r0, vl);
            neighbor_sum = __riscv_vadd_vv_u64m2(neighbor_sum, sum_rp, vl);

            vuint64m2_t center_w = __riscv_vwaddu_vx_u64m2(r0m, 0u, vl);
            vuint64m2_t vval = __riscv_vadd_vv_u64m2(neighbor_sum, center_w, vl);
            vval = __riscv_vsrl_vx_u64m2(vval, 1, vl);

            vuint64m2_t vsteps = __riscv_vmv_v_x_u64m2(0ULL, vl);
            vbool32_t active = __riscv_vmsne_vx_u64m2_b32(vval, 1ULL, vl);

            for (unsigned int iter = 0; iter < max_steps; ++iter) {
                if (__riscv_vcpop_m_b32(active, vl) == 0) {
                    break;
                }

                vuint64m2_t lsb = __riscv_vand_vx_u64m2(vval, 1ULL, vl);
                vbool32_t modd = __riscv_vmsne_vx_u64m2_b32(lsb, 0ULL, vl);
                vbool32_t modda = __riscv_vmand_mm_b32(active, modd, vl);

                vuint64m2_t vodd =
                    __riscv_vadd_vx_u64m2(__riscv_vmul_vx_u64m2(vval, 3ULL, vl), 1ULL, vl);
                vuint64m2_t veven = __riscv_vsrl_vx_u64m2(vval, 1, vl);

                vuint64m2_t vnext = __riscv_vmerge_vvm_u64m2(veven, vodd, modda, vl);
                vval = __riscv_vmerge_vvm_u64m2(vval, vnext, active, vl);

                vsteps = __riscv_vadd_vx_u64m2_m(active, vsteps, 1ULL, vl);
                active = __riscv_vmand_mm_b32(active, __riscv_vmsne_vx_u64m2_b32(vval, 1ULL, vl), vl);
            }

            vuint32m1_t vout32 = __riscv_vnsrl_wx_u32m1(vval, 0, vl);
            __riscv_vse32_v_u32m1(dstrow + c, vout32, vl);

            vacc = __riscv_vadd_vv_u64m2(vacc, vsteps, vl);
            c += (int)vl;
        }

        for (; c < c_end; ++c) {
            unsigned long long neighbor_sum = 0ULL;
            for (int rr = r - 1; rr <= r + 1; ++rr) {
                const unsigned int *srow = src + rr * src_stride;
                neighbor_sum += (unsigned long long)srow[c - 1];
                neighbor_sum += (unsigned long long)srow[c];
                neighbor_sum += (unsigned long long)srow[c + 1];
            }

            unsigned long long value =
                ((unsigned long long)src[r * src_stride + c] + neighbor_sum) >> 1;

            unsigned int steps = 0;
            while (value != 1ULL && steps < max_steps) {
                if (value & 1ULL) {
                    value = value * 3ULL + 1ULL;
                } else {
                    value >>= 1;
                }
                ++steps;
            }

            dstrow[c] = (uint32_t)value;
            total_steps += (long long)steps;
        }

        {
            int clast = cols - 1;
            unsigned long long neighbor_sum = 0ULL;
            for (int rr = r - 1; rr <= r + 1; ++rr) {
                if ((unsigned)rr >= (unsigned)rows) {
                    continue;
                }
                const unsigned int *srow = src + rr * src_stride;
                for (int cc = clast - 1; cc <= clast + 1; ++cc) {
                    if ((unsigned)cc < (unsigned)cols) {
                        neighbor_sum += (unsigned long long)srow[cc];
                    }
                }
            }

            unsigned long long value =
                ((unsigned long long)src[r * src_stride + clast] + neighbor_sum) >> 1;

            unsigned int steps = 0;
            while (value != 1ULL && steps < max_steps) {
                if (value & 1ULL) {
                    value = value * 3ULL + 1ULL;
                } else {
                    value >>= 1;
                }
                ++steps;
            }

            dstrow[clast] = (uint32_t)value;
            total_steps += (long long)steps;
        }

        vuint64m1_t vzero = __riscv_vmv_v_x_u64m1(0ULL, 1);
        vuint64m1_t vred = __riscv_vredsum_vs_u64m2_u64m1(vacc, vzero, vlmax);
        total_steps += (long long)__riscv_vmv_x_s_u64m1_u64(vred);
    }

    return total_steps;
}
