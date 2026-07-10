/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6435
 * Dataset record id: teacher::codenet_87b561348a1ea160_variant_a::minimal_main_loop_v1
 * sample_id: codenet_87b561348a1ea160_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_fission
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
int stride_prefix_gcd(const unsigned int *src, int n, int stride,
                      unsigned int min_keep, unsigned int *dst, int dst_cap) {
    if (src == 0 || dst == 0 || n <= 0 || stride <= 0 || dst_cap <= 0) {
        return 0;
    }

    int idx = 0;
    int written = 0;
    unsigned int running = 0;

    while (idx < n && written < dst_cap) {
        unsigned int v = src[idx];
        if (v >= min_keep) {
            if (running == 0) {
                running = v;
            } else {
                unsigned int a = running;
                unsigned int b = v;
                while (b != 0) {
                    unsigned int r = a % b;
                    a = b;
                    b = r;
                }
                running = a;
            }

            dst[written] = running;
            written++;

            if (running == 1U) {
                int j = idx + stride;
                while (j < n && written < dst_cap) {
                    if (src[j] >= min_keep) {
                        dst[written] = 1U;
                        written++;
                    }
                    j += stride;
                }
                break;
            }
        }

        idx += stride;
    }

    return written;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int stride_prefix_gcd(const unsigned int *src, int n, int stride, unsigned int min_keep, unsigned int *dst, int dst_cap)
{
    if (src == 0 || dst == 0 || n <= 0 || stride <= 0 || dst_cap <= 0) {
        return 0;
    }

    int written = 0;
    unsigned int running = 0;

    int idx = 0;
    for (; idx < n && written < dst_cap; idx += stride) {
        const unsigned int v = src[idx];
        if (v < min_keep) {
            continue;
        }
        if (running == 0U) {
            running = v;
        } else {
            unsigned int a = running;
            unsigned int b = v;
            while (b != 0U) {
                unsigned int r = a % b;
                a = b;
                b = r;
            }
            running = a;
        }

        dst[written] = running;
        written++;

        if (running == 1U) {
            idx += stride;
            break;
        }
    }

    if (running != 1U || written >= dst_cap || idx >= n) {
        return written;
    }

    const ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(uint32_t);

    while (idx < n && written < dst_cap) {
        const int remaining_steps = 1 + (n - 1 - idx) / stride;
        size_t vl = __riscv_vsetvl_e32m1((size_t)remaining_steps);

        vuint32m1_t vs = __riscv_vlse32_v_u32m1((const uint32_t *)(src + idx), byte_stride, vl);
        vbool32_t m = __riscv_vmsgeu_vx_u32m1_b32(vs, (uint32_t)min_keep, vl);
        size_t hits = __riscv_vcpop_m_b32(m, vl);

        const size_t cap_left = (size_t)(dst_cap - written);
        if (hits > cap_left) {
            hits = cap_left;
        }

        size_t out = 0;
        while (out < hits) {
            size_t vlw = __riscv_vsetvl_e32m1(hits - out);
            vuint32m1_t vone = __riscv_vmv_v_x_u32m1(1, vlw);
            __riscv_vse32_v_u32m1((uint32_t *)(dst + written + (int)out), vone, vlw);
            out += vlw;
        }

        written += (int)hits;
        idx += (int)vl * stride;
    }

    return written;
}
