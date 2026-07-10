/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7275
 * Dataset record id: teacher::codenet_5c9c16252cf605fc_variant_a::grounded_direct_v1
 * sample_id: codenet_5c9c16252cf605fc_variant_a
 * split: test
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
int blockwise_min_reduce(const int *src, int n, int stride, int block_len,
                         int diff_gate, int *mins, int mins_cap,
                         long long *penalty_sum) {
    if (penalty_sum) {
        *penalty_sum = 0;
    }
    if (src == 0 || mins == 0 || n <= 0 || stride <= 0 || block_len <= 0 || mins_cap <= 0) {
        return 0;
    }

    int written = 0;
    long long acc = 0;

    for (int base = 0; base < n && written < mins_cap; base += block_len) {
        int end = base + block_len;
        if (end > n) {
            end = n;
        }

        int min_i = base;
        int min_v = src[base * stride];
        for (int i = base + 1; i < end; ++i) {
            int v = src[i * stride];
            if (v < min_v) {
                min_v = v;
                min_i = i;
            }
        }

        mins[written++] = min_v;

        for (int i = base; i < end; ++i) {
            int v = src[i * stride];
            int diff = v - min_v;
            if (i != min_i && diff >= diff_gate) {
                acc += (long long)diff;
            }
        }
    }

    if (penalty_sum) {
        *penalty_sum = acc;
    }
    return written;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int blockwise_min_reduce(const int *src, int n, int stride, int block_len, int diff_gate, int *mins, int mins_cap, long long *penalty_sum)
{
    if (penalty_sum) {
        *penalty_sum = 0;
    }
    if (src == 0 || mins == 0 || n <= 0 || stride <= 0 || block_len <= 0 || mins_cap <= 0) {
        return 0;
    }

    int written = 0;
    long long acc = 0;
    long byte_stride = (long)stride * (long)sizeof(int);

    for (int base = 0; base < n && written < mins_cap; base += block_len) {
        int end = base + block_len;
        if (end > n) {
            end = n;
        }

        int len = end - base;

        size_t vl_init = __riscv_vsetvl_e32m1((size_t)len);
        vint32m1_t vmin_acc = __riscv_vmv_v_x_i32m1(2147483647, vl_init);

        int off = 0;
        while (off < len) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(len - off));
            const int *p = src + (long)(base + off) * (long)stride;
            vint32m1_t vv = __riscv_vlse32_v_i32m1(p, byte_stride, vl);
            vmin_acc = __riscv_vmin_vv_i32m1(vmin_acc, vv, vl);
            off += (int)vl;
        }

        vint32m1_t vmin_init = __riscv_vmv_v_x_i32m1(2147483647, vl_init);
        vint32m1_t vmin_red = __riscv_vredmin_vs_i32m1_i32m1(vmin_acc, vmin_init, vl_init);
        int32_t min_v32 = 2147483647;
        __riscv_vse32_v_i32m1(&min_v32, vmin_red, (size_t)1);
        int min_v = (int)min_v32;

        mins[written++] = min_v;

        int found_min_slot = 0;
        (void)__riscv_vsetvl_e64m2((size_t)len);
        vint64m2_t vacc = __riscv_vmv_v_x_i64m2((int64_t)0, vl_init);

        off = 0;
        while (off < len) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(len - off));
            const int *p = src + (long)(base + off) * (long)stride;
            vint32m1_t vv = __riscv_vlse32_v_i32m1(p, byte_stride, vl);
            vint32m1_t vdiff = __riscv_vsub_vx_i32m1(vv, min_v, vl);

            vbool32_t m_ge = __riscv_vmsge_vx_i32m1_b32(vdiff, diff_gate, vl);

            if (!found_min_slot) {
                vbool32_t m_eq = __riscv_vmseq_vx_i32m1_b32(vv, min_v, vl);
                long first = __riscv_vfirst_m_b32(m_eq, vl);
                if (first >= 0) {
                    found_min_slot = 1;
                    vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
                    vbool32_t m_skip = __riscv_vmseq_vx_u32m1_b32(vid, (uint32_t)first, vl);
                    vbool32_t m_keep = __riscv_vmnot_m_b32(m_skip, vl);
                    m_ge = __riscv_vmand_mm_b32(m_ge, m_keep, vl);
                }
            }

            vbool32_t m_not = __riscv_vmnot_m_b32(m_ge, vl);
            vdiff = __riscv_vmerge_vxm_i32m1(vdiff, 0, m_not, vl);
            vint64m2_t vdiff64 = __riscv_vsext_vf2_i64m2(vdiff, vl);
            vacc = __riscv_vadd_vv_i64m2(vacc, vdiff64, vl);
            off += (int)vl;
        }

        size_t vl64 = __riscv_vsetvl_e64m2((size_t)len);
        vint64m1_t vzero = __riscv_vmv_v_x_i64m1((int64_t)0, vl64);
        vint64m1_t vsum = __riscv_vredsum_vs_i64m2_i64m1(vacc, vzero, vl64);
        int64_t block_sum = 0;
        __riscv_vse64_v_i64m1(&block_sum, vsum, (size_t)1);
        acc += (long long)block_sum;
    }

    if (penalty_sum) {
        *penalty_sum = acc;
    }
    return written;
}
