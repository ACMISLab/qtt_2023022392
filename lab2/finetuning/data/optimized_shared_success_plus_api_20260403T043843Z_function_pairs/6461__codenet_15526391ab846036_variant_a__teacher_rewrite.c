/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6461
 * Dataset record id: teacher::codenet_15526391ab846036_variant_a::invalid_symbol_blacklist_retry_v1
 * sample_id: codenet_15526391ab846036_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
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
int alpha_stride_reduce(const char *str, int len, int start, int stride, int *run_lengths, int max_runs)
{
    int i;
    int run_len = 0;
    int run_id = 0;
    int weighted_sum = 0;

    if (str == 0 || run_lengths == 0 || len <= 0 || stride <= 0 || start < 0 || start >= len || max_runs <= 0) {
        return 0;
    }

    for (i = start; i < len; i += stride) {
        unsigned char c = (unsigned char)str[i];
        if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z')) {
            run_len++;
        } else if (run_len > 0) {
            run_lengths[run_id] = run_len;
            weighted_sum += run_len * (run_id + 1);
            run_id++;
            run_len = 0;
            if (run_id >= max_runs) {
                break;
            }
        }
    }

    if (run_len > 0 && run_id < max_runs) {
        run_lengths[run_id] = run_len;
        weighted_sum += run_len * (run_id + 1);
    }

    return weighted_sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int alpha_stride_reduce(const char *str, int len, int start, int stride, int *run_lengths, int max_runs)
{
    int run_len = 0;
    int run_id = 0;
    int weighted_sum = 0;

    if (str == 0 || run_lengths == 0 || len <= 0 || stride <= 0 || start < 0 || start >= len || max_runs <= 0) {
        return 0;
    }

    const int count = ((len - start - 1) / stride) + 1;
    const ptrdiff_t byte_stride = (ptrdiff_t)stride;
    int stop = 0;

    for (int k = 0; k < count && !stop; ) {
        size_t vl = __riscv_vsetvl_e8m1((size_t)(count - k));
        const uint8_t *base = (const uint8_t *)(str + start + k * stride);
        vuint8m1_t v = __riscv_vlse8_v_u8m1(base, byte_stride, vl);

        vbool8_t m_u = __riscv_vmand_mm_b8(__riscv_vmsgeu_vx_u8m1_b8(v, (uint8_t)'A', vl),
                                           __riscv_vmsleu_vx_u8m1_b8(v, (uint8_t)'Z', vl), vl);
        vbool8_t m_l = __riscv_vmand_mm_b8(__riscv_vmsgeu_vx_u8m1_b8(v, (uint8_t)'a', vl),
                                           __riscv_vmsleu_vx_u8m1_b8(v, (uint8_t)'z', vl), vl);
        vbool8_t m_alpha = __riscv_vmor_mm_b8(m_u, m_l, vl);
        vbool8_t m_nonalpha = __riscv_vmnot_m_b8(m_alpha, vl);

        if (__riscv_vfirst_m_b8(m_nonalpha, vl) < 0) {
            run_len += (int)vl;
        } else {
            const vuint8m1_t vid = __riscv_vid_v_u8m1(vl);
            int pos = 0;
            while (pos < (int)vl) {
                vbool8_t m_ge = __riscv_vmsgeu_vx_u8m1_b8(vid, (uint8_t)pos, vl);
                vbool8_t m_scan = __riscv_vmand_mm_b8(m_nonalpha, m_ge, vl);
                long idx = __riscv_vfirst_m_b8(m_scan, vl);
                if (idx < 0) {
                    run_len += (int)vl - pos;
                    break;
                }

                run_len += (int)idx - pos;
                if (run_len > 0) {
                    run_lengths[run_id] = run_len;
                    weighted_sum += run_len * (run_id + 1);
                    run_id++;
                    run_len = 0;
                    if (run_id >= max_runs) {
                        stop = 1;
                        break;
                    }
                }

                pos = (int)idx + 1;
            }
        }

        k += (int)vl;
    }

    if (run_len > 0 && run_id < max_runs) {
        run_lengths[run_id] = run_len;
        weighted_sum += run_len * (run_id + 1);
    }

    return weighted_sum;
}
