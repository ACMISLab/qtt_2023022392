/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4891
 * Dataset record id: teacher::codenet_bf8b1c85c61a1507_variant_a::grounded_direct_v1
 * sample_id: codenet_bf8b1c85c61a1507_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: cpp_corpus_thealgorithms_fission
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
int reduce_with_adaptive_stride(const int *data, const unsigned char *stride_map, int n, int start, int threshold, int *hit_count) {
    if (n <= 0 || start < 0 || start >= n) {
        if (hit_count) {
            *hit_count = 0;
        }
        return 0;
    }

    int cap = threshold < 0 ? -threshold : threshold;
    int idx = start;
    int acc = 0;
    int hits = 0;

    while (idx < n) {
        int value = data[idx];
        if (value > cap) {
            acc += cap;
            hits++;
        } else if (value < -cap) {
            acc -= cap;
            hits++;
        } else {
            acc += value;
        }

        int step = (int)stride_map[idx];
        if (step == 0) {
            step = 1 + (idx & 1);
        }
        idx += step;
    }

    if (hit_count) {
        *hit_count = hits;
    }
    return acc;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int reduce_with_adaptive_stride(const int *data, const unsigned char *stride_map, int n, int start, int threshold, int *hit_count)
{
    if (n <= 0 || start < 0 || start >= n) {
        if (hit_count) {
            *hit_count = 0;
        }
        return 0;
    }

    int cap = threshold < 0 ? -threshold : threshold;
    int idx = start;
    int acc = 0;
    int hits = 0;

    const size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    const vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);
    const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vacc = vzero;
    vint32m1_t vhits = vzero;

    while (idx < n) {
        int step0 = (int)stride_map[idx];
        if (step0 == 0) {
            step0 = 1 + (idx & 1);
        }

        int run_count = 0;
        int probe = idx;
        while (probe < n) {
            int s = (int)stride_map[probe];
            if (s == 0) {
                s = 1 + (probe & 1);
            }
            if (s != step0) {
                break;
            }
            ++run_count;
            probe += step0;
        }

        const long byte_stride = (long)step0 * (long)sizeof(int);
        const int *base = data + idx;

        int processed = 0;
        while (processed < run_count) {
            const int remaining = run_count - processed;
            const ptrdiff_t offset = (ptrdiff_t)processed * (ptrdiff_t)step0;
            const int *ptr = base + offset;

            if (remaining >= (int)vlmax) {
                const vint32m1_t vs = __riscv_vlse32_v_i32m1(ptr, byte_stride, vlmax);

                const vbool32_t m_hi = __riscv_vmsgt_vx_i32m1_b32(vs, cap, vlmax);
                const vbool32_t m_lo = __riscv_vmslt_vx_i32m1_b32(vs, -cap, vlmax);
                vhits = __riscv_vadd_vx_i32m1_m(m_hi, vhits, 1, vlmax);
                vhits = __riscv_vadd_vx_i32m1_m(m_lo, vhits, 1, vlmax);

                vint32m1_t vclamp = __riscv_vmax_vx_i32m1(vs, -cap, vlmax);
                vclamp = __riscv_vmin_vx_i32m1(vclamp, cap, vlmax);
                vacc = __riscv_vadd_vv_i32m1(vacc, vclamp, vlmax);

                processed += (int)vlmax;
            } else {
                const vbool32_t m = __riscv_vmsltu_vx_u32m1_b32(vid, (unsigned)remaining, vlmax);
                const vint32m1_t vs = __riscv_vlse32_v_i32m1_m(m, ptr, byte_stride, vlmax);

                vbool32_t m_hi = __riscv_vmsgt_vx_i32m1_b32(vs, cap, vlmax);
                vbool32_t m_lo = __riscv_vmslt_vx_i32m1_b32(vs, -cap, vlmax);
                m_hi = __riscv_vmand_mm_b32(m_hi, m, vlmax);
                m_lo = __riscv_vmand_mm_b32(m_lo, m, vlmax);
                vhits = __riscv_vadd_vx_i32m1_m(m_hi, vhits, 1, vlmax);
                vhits = __riscv_vadd_vx_i32m1_m(m_lo, vhits, 1, vlmax);

                vint32m1_t vclamp = __riscv_vmax_vx_i32m1(vs, -cap, vlmax);
                vclamp = __riscv_vmin_vx_i32m1(vclamp, cap, vlmax);
                vacc = __riscv_vadd_vv_i32m1_m(m, vacc, vclamp, vlmax);

                processed = run_count;
            }
        }

        idx = probe;
    }

    const vint32m1_t red_acc = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
    const vint32m1_t red_hits = __riscv_vredsum_vs_i32m1_i32m1(vhits, vzero, vlmax);
    acc = __riscv_vmv_x_s_i32m1_i32(red_acc);
    hits = __riscv_vmv_x_s_i32m1_i32(red_hits);

    if (hit_count) {
        *hit_count = hits;
    }
    return acc;
}
