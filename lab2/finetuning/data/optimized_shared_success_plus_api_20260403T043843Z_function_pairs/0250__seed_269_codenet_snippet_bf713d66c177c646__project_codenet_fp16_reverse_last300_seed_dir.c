/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0250
 * Dataset record id: seed_269_codenet_snippet_bf713d66c177c646
 * sample_id: seed_269_codenet_snippet_bf713d66c177c646
 * split: train
 * source: project_codenet_fp16_reverse_last300_seed_dir
 * source_origin: project_codenet_cpp1000_fp16acc32_seed_files_reverse_last300
 * profile_bucket: 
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
double seed_fn_269_codenet_snip(const _Float16 *restrict buf, int n) {
    int idx = 0;
    int sign = 0;
    if (idx < n) {
        int ch0 = (int)((float)buf[idx]);
        if (ch0 == '-' || ch0 == '+') {
            sign = (ch0 == '-');
            idx++;
        }
    }
    double x = 0.0;
    for (; idx < n; idx++) {
        int ch = (int)((float)buf[idx]);
        if (ch < '0' || ch > '9') {
            break;
        }
        x = x * 10.0 + (double)(ch - '0');
    }
    if (idx < n) {
        int ch = (int)((float)buf[idx]);
        if (ch == '.') {
            double tmp = 1.0;
            for (idx = idx + 1; idx < n; idx++) {
                ch = (int)((float)buf[idx]);
                if (ch < '0' || ch > '9') {
                    break;
                }
                tmp /= 10.0;
                x += tmp * (double)(ch - '0');
            }
        }
    }
    if (sign) {
        x = -x;
    }
    return x;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double seed_fn_269_codenet_snip(const _Float16 *restrict buf, int n)
{
    int idx = 0;
    int sign = 0;
    if (idx < n) {
        int ch0 = (int)((float)buf[idx]);
        if (ch0 == '-' || ch0 == '+') {
            sign = (ch0 == '-');
            idx++;
        }
    }

    double x = 0.0;
    if (idx < n) {
        int end = idx;
        while (end < n) {
            size_t vl = __riscv_vsetvl_e16m1((size_t)(n - end));
            vfloat16m1_t v = __riscv_vle16_v_f16m1(buf + end, vl);
            vbool16_t ge0 = __riscv_vmfge_vf_f16m1_b16(v, (_Float16)'0', vl);
            vbool16_t le9 = __riscv_vmfle_vf_f16m1_b16(v, (_Float16)'9', vl);
            vbool16_t digit = __riscv_vmand_mm_b16(ge0, le9, vl);
            vbool16_t not_digit = __riscv_vmnot_m_b16(digit, vl);
            long pos = __riscv_vfirst_m_b16(not_digit, vl);
            if (pos >= 0) {
                end += (int)pos;
                break;
            }
            end += (int)vl;
        }
        for (; idx < end; idx++) {
            int ch = (int)((float)buf[idx]);
            x = x * 10.0 + (double)(ch - '0');
        }
    }

    if (idx < n) {
        int ch = (int)((float)buf[idx]);
        if (ch == '.') {
            int fidx = idx + 1;
            int end = fidx;
            while (end < n) {
                size_t vl = __riscv_vsetvl_e16m1((size_t)(n - end));
                vfloat16m1_t v = __riscv_vle16_v_f16m1(buf + end, vl);
                vbool16_t ge0 = __riscv_vmfge_vf_f16m1_b16(v, (_Float16)'0', vl);
                vbool16_t le9 = __riscv_vmfle_vf_f16m1_b16(v, (_Float16)'9', vl);
                vbool16_t digit = __riscv_vmand_mm_b16(ge0, le9, vl);
                vbool16_t not_digit = __riscv_vmnot_m_b16(digit, vl);
                long pos = __riscv_vfirst_m_b16(not_digit, vl);
                if (pos >= 0) {
                    end += (int)pos;
                    break;
                }
                end += (int)vl;
            }

            double tmp = 1.0;
            for (idx = fidx; idx < end; idx++) {
                ch = (int)((float)buf[idx]);
                tmp /= 10.0;
                x += tmp * (double)(ch - '0');
            }
        }
    }

    if (sign) x = -x;
    return x;
}
