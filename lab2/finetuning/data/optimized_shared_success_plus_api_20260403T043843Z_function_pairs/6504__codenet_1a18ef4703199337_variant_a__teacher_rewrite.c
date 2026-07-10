/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6504
 * Dataset record id: teacher::codenet_1a18ef4703199337_variant_a::invalid_symbol_blacklist_retry_v1
 * sample_id: codenet_1a18ef4703199337_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: c_corpus_thealgorithms_fission
 * profile_bucket: vec1d_int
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
int rebuild_histogram_strided(const int *bins, int bin_count, int min_value,
                              int *dst, int dst_len, int stride, long long *accum)
{
    int b;
    int cursor = 0;
    long long sum = 0;

    if (!bins || !dst || bin_count <= 0 || dst_len <= 0) {
        if (accum) {
            *accum = 0;
        }
        return 0;
    }

    if (stride <= 0) {
        stride = 1;
    }

    for (b = 0; b < bin_count && cursor < dst_len; ++b) {
        int remaining = bins[b];
        int value = min_value + b;

        while (remaining > 0 && cursor < dst_len) {
            int pos = (cursor * stride) % dst_len;
            int old = *(dst + pos);

            if (old < value) {
                *(dst + pos) = value;
            } else if (old > value) {
                *(dst + pos) = old - 1;
            } else {
                *(dst + pos) = old;
            }

            sum += *(dst + pos);
            --remaining;
            ++cursor;
        }
    }

    if (accum) {
        *accum = sum;
    }

    return cursor;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int rebuild_histogram_strided(const int *bins, int bin_count, int min_value, int *dst, int dst_len, int stride, long long *accum)
{
    int b;
    int cursor = 0;

    if (!bins || !dst || bin_count <= 0 || dst_len <= 0) {
        if (accum) {
            *accum = 0;
        }
        return 0;
    }

    if (stride <= 0) {
        stride = 1;
    }

    int gcd_a = stride;
    int gcd_b = dst_len;
    while (gcd_b != 0) {
        int t = gcd_a % gcd_b;
        gcd_a = gcd_b;
        gcd_b = t;
    }
    if (gcd_a < 0) {
        gcd_a = -gcd_a;
    }
    if (gcd_a == 0) {
        gcd_a = 1;
    }
    int max_unique = dst_len / gcd_a;

    if (max_unique <= 1) {
        long long sum = 0;

        for (b = 0; b < bin_count && cursor < dst_len; ++b) {
            int remaining = bins[b];
            int value = min_value + b;

            while (remaining > 0 && cursor < dst_len) {
                int pos = (cursor * stride) % dst_len;
                int old = dst[pos];

                if (old < value) {
                    dst[pos] = value;
                } else if (old > value) {
                    dst[pos] = old - 1;
                } else {
                    dst[pos] = old;
                }

                sum += (long long)dst[pos];
                --remaining;
                ++cursor;
            }
        }

        if (accum) {
            *accum = sum;
        }
        return cursor;
    }

    const size_t vlmax64 = __riscv_vsetvlmax_e64m2();
    vint64m2_t vsum64 = __riscv_vmv_v_x_i64m2(0, vlmax64);

    const uint32_t dst_len_u = (uint32_t)dst_len;
    uint32_t stride_u = (uint32_t)stride;
    if (dst_len_u != 0) {
        stride_u %= dst_len_u;
    }

    for (b = 0; b < bin_count && cursor < dst_len; ++b) {
        int remaining = bins[b];
        int value = min_value + b;

        while (remaining > 0 && cursor < dst_len) {
            int chunk = remaining;
            int room = dst_len - cursor;
            if (chunk > room) {
                chunk = room;
            }
            if (chunk > max_unique) {
                chunk = max_unique;
            }

            int done = 0;
            while (done < chunk) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(chunk - done));
                vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
                vuint32m1_t vcur = __riscv_vadd_vx_u32m1(vid, (uint32_t)(cursor + done), vl);

                vuint32m1_t vprod = __riscv_vmul_vx_u32m1(vcur, stride_u, vl);
                vuint32m1_t vpos = __riscv_vremu_vx_u32m1(vprod, dst_len_u, vl);
                vuint32m1_t voff = __riscv_vmul_vx_u32m1(vpos, 4u, vl);

                vint32m1_t vold = __riscv_vluxei32_v_i32m1((const int32_t *)dst, voff, vl);
                vint32m1_t vmax = __riscv_vmax_vx_i32m1(vold, value, vl);
                vbool32_t m_gt = __riscv_vmsne_vx_i32m1_b32(vmax, value, vl);
                vint32m1_t vminus = __riscv_vsub_vx_i32m1(vmax, 1, vl);
                vint32m1_t vnew = __riscv_vmerge_vvm_i32m1(vmax, vminus, m_gt, vl);

                __riscv_vsuxei32_v_i32m1((int32_t *)dst, voff, vnew, vl);

                vint64m2_t vnew64 = __riscv_vwadd_vx_i64m2(vnew, 0, vl);
                vsum64 = __riscv_vadd_vv_i64m2(vsum64, vnew64, vl);

                done += (int)vl;
            }

            remaining -= chunk;
            cursor += chunk;
        }
    }

    if (accum) {
        vint64m1_t v0 = __riscv_vmv_v_x_i64m1(0, 1);
        vint64m1_t red = __riscv_vredsum_vs_i64m2_i64m1(vsum64, v0, vlmax64);
        *accum = (long long)__riscv_vmv_x_s_i64m1_i64(red);
    }

    return cursor;
}
